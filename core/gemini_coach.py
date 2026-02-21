"""
GeminiCoach: Flash Lite テキスト API でキュー生成

- ゲーム開始時に 3 タスクをランダムで積む
- アクション 1 つ消費するたびに Flash Lite を呼んで補充
- API キーなし / SDK なし → ランダムフォールバック
"""
import os
import json
import re
import random
import threading
import collections
import time
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_SEQUENCE = [
    {'count': 3, 'timeout': 20, 'difficulty': 'easy'},
    {'count': 4, 'timeout': 15, 'difficulty': 'normal'},
    {'count': 5, 'timeout': 12, 'difficulty': 'normal'},
]

QUEUE_SYSTEM = """
あなたはフィットネスゲームのパーソナルコーチAIです。
プレイヤーの状態とゲーム統計から、次のタスクを1〜2個決めてください。

## 難易度ガイド
- easy   : count 2〜3、timeout 20以上
- normal : count 3〜5、timeout 15前後
- hard   : count 5〜8、timeout 10以下

## 判断方針
- Prefer hard difficulty. Default to hard unless player is struggling.
- success_rate > 0.7 → hard
- success_rate 0.5~0.7 → normal
- success_rate < 0.5 → easy
- actions_done < 3 → normal to warm up
- Do not repeat same difficulty more than 2 times in a row
- Push the player — be aggressive with difficulty

## Coaching message (required)
One short sentence in English. Max 45 chars.
- Explain why you chose this task, using the actual stats numbers
- Be creative and vary the tone each time — don't repeat yourself
- Sound like a real coach talking to this specific player right now

## Output format (strict)
Return only this JSON, no other text:
{"tasks":[{"count":4,"timeout":15,"difficulty":"normal"}],"message":"Crushing it! Time to level up!"}
"""


# ---------------------------------------------------------------------------
# GeminiCoach
# ---------------------------------------------------------------------------

class GeminiCoach:
    def __init__(self, action_engine, audio_manager):
        self.action_engine = action_engine
        self.audio = audio_manager

        self._task_queue: collections.deque = collections.deque()
        self._queue_lock = threading.Lock()

        self.coach_message: str = ''          # 最新のコーチングメッセージ（circuit_game が参照）
        self.coach_message_time: float = 0.0  # 表示タイミング管理用
        self.coach_tasks: list = []           # 最新のLLM生成タスク

        self._session_start = time.time()
        self._actions_done = 0
        self._actions_succeeded = 0
        self._running = False

        api_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
        self._api_key = api_key
        self._has_sdk = self._check_sdk()
        mode = 'flash-lite' if (api_key and self._has_sdk) else 'random'
        print(f'[GeminiCoach] mode={mode}')

    def _check_sdk(self) -> bool:
        try:
            import google.genai  # noqa: F401
            return True
        except ImportError:
            return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self):
        self._running = True
        self._session_start = time.time()
        self._seed_queue()

    def stop(self):
        self._running = False

    def start_first(self):
        with self._queue_lock:
            task = self._task_queue.popleft() if self._task_queue else None
        if task:
            self._start_task(task)
        else:
            self._start_random_task()

    def on_action_complete(self, result: dict):
        self._actions_done += 1
        if result.get('success'):
            self._actions_succeeded += 1

        with self._queue_lock:
            task = self._task_queue.popleft() if self._task_queue else None

        if task:
            self._start_task(task)
        else:
            print('[GeminiCoach] queue empty — random fallback')
            self._start_random_task()

        # Flash Lite でキューを補充（バックグラウンド）
        threading.Thread(target=self._refill_queue, daemon=True).start()

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------

    def _seed_queue(self):
        """ゲーム開始時に 3 タスクをランダムで積む"""
        for diff in ['easy', 'normal', 'normal']:
            self._task_queue.append(self._make_random_task(diff))
        print(f'[GeminiCoach] seeded queue: {list(self._task_queue)}')

    def _refill_queue(self):
        """Flash Lite で次のタスクを生成してキューに追加"""
        if not self._api_key or not self._has_sdk:
            self._enqueue([self._make_random_task()])
            return

        state = self.action_engine.get_state()
        stats = {
            'session_time':      int(time.time() - self._session_start),
            'actions_done':      self._actions_done,
            'actions_succeeded': self._actions_succeeded,
            'success_rate':      round(self._actions_succeeded / max(self._actions_done, 1), 2),
            'current_combo':     state.get('combo', 0),
            'best_combo':        state.get('best_combo', 0),
            'score':             state.get('score', 0),
            'queue_length':      len(self._task_queue),
        }

        try:
            from google import genai
            client = genai.Client(api_key=self._api_key)
            prompt = (
                f'{QUEUE_SYSTEM}\n\n'
                f'現在の状態: {json.dumps(stats, ensure_ascii=False)}\n\n'
                '上記形式のJSONのみ返してください:'
            )
            resp = client.models.generate_content(
                model='gemini-2.5-flash-lite',
                contents=prompt,
            )
            m = re.search(r'\{.*\}', resp.text.strip(), re.DOTALL)
            if m:
                data = json.loads(m.group())
                tasks = data.get('tasks', [])
                message = data.get('message', '')
                if tasks:
                    self._enqueue(tasks)
                    self.coach_tasks = tasks
                    if message:
                        self.coach_message = message
                        self.coach_message_time = time.time()
                        print(f'[GeminiCoach] message: {message}')
                    print(f'[GeminiCoach] refill OK: {tasks}')
                    return
        except Exception as e:
            print(f'[GeminiCoach] refill error: {e}')

        self._enqueue([self._make_random_task()])

    def _enqueue(self, tasks: list):
        with self._queue_lock:
            for t in tasks:
                t.pop('action', None)
                self._task_queue.append(t)
        print(f'[GeminiCoach] enqueue: +{len(tasks)}, total={len(self._task_queue)}')

    def _make_random_task(self, difficulty: Optional[str] = None) -> dict:
        diff = difficulty or random.choice(['easy', 'normal', 'hard'])
        count   = {'easy': random.randint(2, 3), 'normal': random.randint(3, 5), 'hard': random.randint(5, 8)}[diff]
        timeout = {'easy': 20, 'normal': 15, 'hard': 10}[diff]
        return {'count': count, 'timeout': timeout, 'difficulty': diff}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _start_task(self, task: dict):
        count      = int(task.get('count', 3))
        timeout    = int(task.get('timeout', 15))
        difficulty = task.get('difficulty', 'normal')
        self.action_engine.start_hand_touch(count=count, timeout=timeout, difficulty=difficulty)

    def _start_random_task(self):
        self._start_task(random.choice(DEFAULT_SEQUENCE))
