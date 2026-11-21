"""Modal private RPC adapter preserving the shared Chat Completions interface."""
import re
import uuid
from pathlib import Path
from .common import canonical


class ModalClient:
    def __init__(self, config):
        import modal
        self.config = config
        self.cls = modal.Cls.from_name(config['provider']['app_name'], config['provider']['class_name'])
        self.chat = self
        self.completions = self
        self.handles = {}

    def create(self, **payload):
        from openai.types.chat import ChatCompletion
        role = next(r for r in ('small', 'large') if self.config[r]['model'] == payload['model'])
        settings = self.config[role]
        if not re.fullmatch(r'[0-9a-f]{40}', settings['revision']):
            raise ValueError('Model revision must be a pinned 40-character SHA')
        if role not in self.handles:
            self.handles[role] = self.cls(model=settings['model'], revision=settings['revision'])
        request_id = uuid.uuid4().hex
        journal = Path('artifacts/rpc_attempts.jsonl')
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open('a') as f:
            f.write(canonical({'request_id': request_id, 'role': role, 'model': settings['model']}) + '\n')
        raw = self.handles[role].complete.remote(payload, request_id)
        return ChatCompletion.model_validate(raw)
