"""
音声割り込みテスト
「疲れた」など言ったとき Gemini が interrupt_with を呼ぶか確認する

使い方:
  uv run python test_live_voice.py
  → 接続後、マイクに向かって「疲れた」「もっとハードに」などと話しかける
  → [TOOL] interrupt_with(...) が出れば成功
"""
import asyncio
import json
import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """
あなたはフィットネスゲームのリアルタイムコーチです。
プレイヤーが手でターゲットをタッチするゲームをしています。

## 役割
- action_started イベントを受け取ったら enqueue_tasks で次の2タスクを積む
- プレイヤーが「疲れた」「きつい」「ゆっくり」と言ったら interrupt_with で easy タスクに差し替える
- 「もっとハードに」「余裕」と言ったら interrupt_with で hard タスクに差し替える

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
        print('→ 話しかけてください（「疲れた」「もっとハードに」など）')
        print('→ Ctrl+C で終了\n')

        # 音声出力ストリーム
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

        mic_task = asyncio.create_task(stream_mic())

        try:
            async for resp in session.receive():
                if hasattr(resp, 'data') and resp.data:
                    arr = np.frombuffer(resp.data, dtype='int16').astype('float32') / 32768.0
                    out_stream.write(arr)

                if hasattr(resp, 'tool_call') and resp.tool_call:
                    for fc in resp.tool_call.function_calls:
                        print(f'\n★ [TOOL] {fc.name}({dict(fc.args)})\n')
                        await session.send_tool_response(
                            function_responses=[{'id': fc.id, 'response': {'ok': True}}]
                        )

            print('[DEBUG] receive loop ended (session closed by server)')

        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f'[ERROR] {type(e).__name__}: {e}')
        finally:
            mic_task.cancel()
            out_stream.stop()
            out_stream.close()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('\n終了')
