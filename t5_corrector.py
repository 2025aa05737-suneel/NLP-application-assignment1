"""Wrapper around a pretrained T5 grammar-correction model (inference only - no fine-tuning here).

Default model : vennify/t5-base-grammar-correction   (task prefix "grammar: ")
Alternative   : prithivida/grammar_error_correcter_v1 (Gramformer's model, prefix "gec: ")

Override with environment variables GEC_MODEL_NAME and GEC_TASK_PREFIX.
The model is loaded lazily on first use so the web app can still start without it.
"""
import os
import threading
from typing import Dict, List


class T5Unavailable(RuntimeError):
    """Raised when torch/transformers or the model weights are not available."""


class T5Corrector:
    def __init__(self, model_name: str = None, prefix: str = None, num_beams: int = 4, max_length: int = 256):
        self.model_name = model_name or os.getenv("GEC_MODEL_NAME", "vennify/t5-base-grammar-correction")
        self.prefix = prefix if prefix is not None else os.getenv("GEC_TASK_PREFIX", "grammar: ")
        self.num_beams = num_beams
        self.max_length = max_length
        self._tok = None
        self._model = None
        self._device = None
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}   # sentence -> raw model output (shared by all T5 modes)

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise T5Unavailable(
                    "torch/transformers are not installed. Run: pip install -r requirements.txt") from exc
            try:
                self._tok = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            except Exception as exc:  # pragma: no cover - network / disk problems
                raise T5Unavailable(f"Could not load model '{self.model_name}': {exc}") from exc
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device).eval()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------ inference
    def correct_batch(self, sentences: List[str], batch_size: int = 8) -> List[str]:
        """Return the model's raw correction for each sentence (cached)."""
        todo = [s for s in dict.fromkeys(sentences) if s not in self._cache]
        if todo:
            self.load()
            import torch
            for i in range(0, len(todo), batch_size):
                chunk = todo[i:i + batch_size]
                enc = self._tok([self.prefix + s for s in chunk], return_tensors="pt",
                                padding=True, truncation=True, max_length=self.max_length).to(self._device)
                with torch.no_grad():
                    out = self._model.generate(**enc, max_length=self.max_length,
                                               num_beams=self.num_beams, early_stopping=True)
                for s, text in zip(chunk, self._tok.batch_decode(out, skip_special_tokens=True)):
                    self._cache[s] = text.strip()
        return [self._cache[s] for s in sentences]
