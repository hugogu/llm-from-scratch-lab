"""Common utilities for experiment zoo — import baseline architecture from step 08."""
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "step_08_pretrain"))
from pretrain import MiniGPT, encode, decode, get_batch_vars, CORPUS_PATH  # noqa
