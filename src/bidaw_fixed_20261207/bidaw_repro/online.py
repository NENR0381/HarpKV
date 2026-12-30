"""Bounded online observations with O(1) active-user notifications."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic
from .core import Access, HitPotential


@dataclass
class SeenRequest:
    user: str
    arrived: float
    prompt_tokens: int


class OnlineState:
    def __init__(self, history_size=1024, train_every=128):
        self.requests = {}
        self.active_epoch = 0
        self.active = Counter()
        self.answers = {}
        self.history = deque(maxlen=history_size)
        self.sequence = 0
        self.train_every = train_every
        self.predictor = None
        self.future = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='bidaw-history')
        self.capacity = None
        self.bytes_per_token = None
        self.last_fit = 0
        self.fit_seconds = 0.
        self._listeners = []

    def add_listener(self, fn):
        if fn not in self._listeners:
            self._listeners.append(fn)

    def clear_listeners(self):
        self._listeners.clear()

    def _notify(self, user, is_active):
        for fn in self._listeners:
            fn(user, is_active)

    def configure(self, capacity, bytes_per_token):
        self.capacity, self.bytes_per_token = capacity, bytes_per_token

    def arrive(self, request_id, user, prompt_tokens, now=None):
        if request_id in self.requests:
            return
        if not isinstance(user, str) or not user:
            raise ValueError('Bidaw requires an explicit conversation/user identity')
        self.requests[request_id] = SeenRequest(user, monotonic() if now is None else now, prompt_tokens)
        was_active = self.active[user] > 0
        self.active[user] += 1
        self.active_epoch += 1
        if not was_active:
            self._notify(user, True)
        if self.capacity is not None:
            self.history.append(Access(user, max(1, prompt_tokens * self.bytes_per_token), self.answers.get(user, 0)))
            self.sequence += 1
            self.poll_training()

    def finish(self, request_id, actual_output_tokens):
        seen = self.requests.pop(request_id, None)
        if seen is None:
            return
        self.answers[seen.user] = actual_output_tokens
        self.active_epoch += 1
        self.active[seen.user] -= 1
        if self.active[seen.user] <= 0:
            self.active.pop(seen.user, None)
            self._notify(seen.user, False)

    def poll_training(self):
        if self.future is not None and self.future.done():
            self.predictor, self.last_fit, self.fit_seconds = self.future.result()
            self.future = None
        if self.capacity is None or self.future is not None or self.sequence - self.last_fit < self.train_every:
            return
        snapshot, cutoff, capacity = tuple(self.history), self.sequence, self.capacity
        def fit():
            begin = monotonic()
            predictor = HitPotential(capacity, [capacity, capacity * 2, capacity * 4, capacity * 8])
            predictor.fit_history(snapshot)
            return predictor, cutoff, monotonic() - begin
        self.future = self.pool.submit(fit)

    def close(self):
        self.pool.shutdown(wait=True)


STATE = OnlineState()
