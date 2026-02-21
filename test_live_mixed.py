"""
音声 + テキストイベント 混在テスト

マイク音声を流しながら、定期的に action_started イベントを
send_client_content でテキスト送信し、Gemini が enqueue_tasks を
呼ぶかどうか確認する。

使い方:
  uv run python test_live_mixed.py
  → 接続後、自動で action_started イベントを 5 秒ごとに送信
  → [TOOL] enqueue_tasks(...) が出れば成功
  → Ctrl+C で終了
"""
import asyncio
import json
import os
import time
import numpy as np
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """
あなたはフィットネスゲームのリアルタイムコーチです。
プレイヤーは壁に出現するターゲットを手でタッチするゲームをしています。

## タスクキューの管理（最重要）
- action_started イベントを受け取ったら、必ず enqueue_tasks で次の2タスクをキューに積む
- queue_length が 0 のときは特に積極的に積む

## 難易度の調整
- easy   : count 2〜3、timeout 20以上
- normal : count 3〜5、timeout 15前後
- hard   : count 5〜8、timeout 10以下

## 話し方
- 短く・明るく日本語で返す
"""

TOOLS = [
    {
        'name': 'enqueue_tasks',
        'description': '次のタスクをキューに積む',
        'parameters': {
            'type': 'object',
            'properties': {
                'tasks': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'count':      {'type': 'integer'},
                            'timeout':    {'type': 'integer'},
                            'difficulty': {'type': 'string', 'enum': ['easy', 'normal', 'hard']},
                        },
                        'required': ['count', 'timeout', 'difficulty'],
                    },
                },
            },
            'required': ['tasks'],
        },
    },
    {
        'name': 'interrupt_with',
        'description': 'キューをクリアして次のアクションを割り込む',
        'parameters': {
            'type': 'object',
            'properties': {
                'count':      {'type': 'integer'},
                'timeout':    {'type': 'integer'},
                'difficulty': {'type': 'string', 'enum': ['easy', 'normal', 'hard']},
            },
            'required': ['count', 'timeout', 'difficulty'],
        },
    },
]


async def main():
    from google import genai
    from google.genai import types as gt
    import sounddevice as sd

    api_key = os.environ.get('GOOGLE_API_KEY')
    client = genai.Client(api_key=api_key)

    tools = [gt.Tool(function_declarations=[
        gt.FunctionDeclaration(**t) for t in TOOLS
    ])]
    config = gt.LiveConnectConfig(
        response_modalities=['AUDIO'],
        system_instruction=SYSTEM_PROMPT,
        tools=tools,
    )

    print('Connecting...')
    async with client.aio.live.connect(
        model='gemini-2.5-flash-native-audio-preview-12-2025',
        config=config,
    ) as session:
        print('Connected ✓')
        print('→ 5秒ごとに action_started イベントを自動送信します')
        print('→ 話しかけると interrupt_with も確認できます')
        print('→ Ctrl+C で終了\n')

        # 音声出力
        out_stream = sd.OutputStream(samplerate=24000, channels=1, dtype='float32')
        out_stream.start()

        # マイク入力タスク
        async def stream_mic():
            RATE, CHUNK = 16000, 1600
            loop = asyncio.get_event_loop()
            q = asyncio.Queue()

            def cb(indata, frames, t, status):
                pcm = (indata[:, 0] * 32767).astype('int16').tobytes()
                loop.call_soon_threadsafe(q.put_nowait, pcm)

            with sd.InputStream(samplerate=RATE, channels=1, dtype='float32',
                                 blocksize=CHUNK, callback=cb):
                while True:
                    pcm = await q.get()
                    await session.send_realtime_input(
                        media={'mime_type': 'audio/pcm', 'data': pcm}
                    )

        # テキストイベント送信タスク（5秒ごと）
        async def send_events():
            score = 0
            combo = 0
            event_count = 0
            start = time.time()

            await asyncio.sleep(2.0)  # 少し待ってから開始

            while True:
                event = {
                    'event': 'action_started',
                    'action': 'hand_touch',
                    'queue_length': 0,
                    'score': score,
                    'combo': combo,
                    'session_time': int(time.time() - start),
                }
                event_count += 1
                score += 10
                combo += 1

                print(f'\n→ [EVENT #{event_count}] {json.dumps(event, ensure_ascii=False)}')
                try:
                    await session.send_realtime_input(
                        text=json.dumps(event, ensure_ascii=False)
                    )
                    print(f'  send_realtime_input(text=...) OK')
                except Exception as e:
                    print(f'  send_realtime_input ERROR: {type(e).__name__}: {e}')

                await asyncio.sleep(5.0)

        mic_task   = asyncio.create_task(stream_mic())
        event_task = asyncio.create_task(send_events())

        try:
            async for resp in session.receive():
                if hasattr(resp, 'data') and resp.data:
                    arr = np.frombuffer(resp.data, dtype='int16').astype('float32') / 32768.0
                    out_stream.write(arr)

                if hasattr(resp, 'tool_call') and resp.tool_call:
                    for fc in resp.tool_call.function_calls:
                        args = {k.strip('"'): v for k, v in fc.args.items()} if fc.args else {}
                        print(f'\n★ [TOOL] {fc.name}({args})\n')
                        await session.send_tool_response(
                            function_responses=[{'id': fc.id, 'response': {'ok': True}}]
                        )
                        await asyncio.sleep(0.3)

                if hasattr(resp, 'text') and resp.text:
                    print(f'[TEXT] {resp.text}')

            print('[DEBUG] receive loop ended')

        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f'[ERROR] {type(e).__name__}: {e}')
        finally:
            mic_task.cancel()
            event_task.cancel()
            out_stream.stop()
            out_stream.close()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('\n終了')
