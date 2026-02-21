"""
Gemini Live + Function Calling の最小テスト
enqueue_tasks が呼ばれるか確認する
"""
import asyncio
import json
import os
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """
あなたはフィットネスゲームのコーチです。
action_started イベントを受け取ったら、必ず enqueue_tasks を呼んで次のタスクを2つ積んでください。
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
]


async def main():
    from google import genai
    from google.genai import types as gt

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

    print('Connecting to Gemini Live...')
    async with client.aio.live.connect(
        model='gemini-2.5-flash-native-audio-preview-12-2025',
        config=config,
    ) as session:
        print('Connected ✓')

        # テストイベントを送る
        event = {
            'event': 'action_started',
            'action': 'hand_touch',
            'queue_length': 0,
            'score': 0,
            'combo': 0,
            'session_time': 0,
        }
        # native-audio モデルは音声入力必須 → サイレンスを先に送る
        import numpy as np
        silence = (np.zeros(16000, dtype='int16')).tobytes()  # 1秒の無音
        await session.send(input={'mime_type': 'audio/pcm', 'data': silence})

        print(f'\n→ Sending event: {json.dumps(event, ensure_ascii=False)}')
        await session.send(input=json.dumps(event, ensure_ascii=False), end_of_turn=True)

        # レスポンスを受け取る
        print('\n← Responses:')
        async for resp in session.receive():
            has_audio = hasattr(resp, 'data') and resp.data
            has_tool  = hasattr(resp, 'tool_call') and resp.tool_call
            has_text  = hasattr(resp, 'text') and resp.text
            turn_done = hasattr(resp, 'server_content') and resp.server_content and getattr(resp.server_content, 'turn_complete', False)

            if has_audio:
                print(f'  [AUDIO] {len(resp.data)} bytes')
            if has_text:
                print(f'  [TEXT]  {resp.text}')
            if has_tool:
                for fc in resp.tool_call.function_calls:
                    print(f'  [TOOL]  {fc.name}({dict(fc.args)})')
                    # ツール結果を返す
                    await session.send(tool_response={
                        'function_responses': [{'id': fc.id, 'response': {'queued': 2}}]
                    })
            if turn_done:
                print('  [TURN COMPLETE]')
                break


if __name__ == '__main__':
    asyncio.run(main())
