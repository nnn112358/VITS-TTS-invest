"""MassTTS を動かすための共通部分。train_masstts.py と trace_masstts.py が読み込む。

MassTTS は NeMo への差し替えファイルだけのリポジトリなので、train_demo.ipynb の手順どおり、NeMo の写しにファイルを上書きして使う。
NeMo の型検査、Lightning、Hydra など、モデルの計算に関係しない部分だけを簡単な代わりに置き換える。モデルの計算をする行は、どれも元のファイルのまま。
"""
from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
MASS, NEMO, WDIR, DATA = ROOT / "repos/MassTTS", ROOT / "repos/NeMo", ROOT / "weights", ROOT / "weights/aishell3_SSB0380"
C = "nemo/collections/"
REPLACED = {  # train_demo.ipynb の 44 番のセルと同じ対応
    "tts_tokenizers.py": C + "common/tokenizers/text_to_speech/tts_tokenizers.py", "dataset.py": C + "tts/data/dataset.py", "tts_data_types.py": C + "tts/torch/tts_data_types.py",
    "fs_model.py": C + "tts/models/fastpitch.py", "fs_modules.py": C + "tts/modules/fastpitch.py", "bert_tsfm.py": C + "tts/modules/transformer.py",
}
REAL = {*REPLACED.values(), *(C + f + ".py" for f in (
    "common/tokenizers/text_to_speech/ipa_lexicon", "common/tokenizers/text_to_speech/tokenizer_utils", "tts/losses/aligner_loss", "tts/losses/fastpitchloss", "tts/modules/aligner", "tts/modules/submodules",
    "tts/modules/hifigan_modules", "tts/models/hifigan", "tts/parts/utils/helpers", "tts/parts/utils/tts_dataset_utils", "asr/modules/audio_preprocessing", "asr/parts/preprocessing/features",
    "asr/parts/preprocessing/segment", "asr/parts/utils/audio_utils"))}
VAL = {"SSB03800009", "SSB03800010", "SSB03800021", "SSB03800031"}  # 学習に使わない文


class Finder:
    """nemo.* の読み込み。REAL は本物、フォルダは中身のないパッケージ、残りはダミーにする"""

    def __init__(self, root):
        self.root = root

    def find_spec(self, name, path=None, target=None):
        if not name.startswith("nemo"):
            return None
        rel = name.replace(".", "/")
        if rel + ".py" in REAL:
            return importlib.util.spec_from_file_location(name, self.root / (rel + ".py"))
        spec = importlib.util.spec_from_loader(name, self, is_package=True)
        spec.submodule_search_locations = [str(self.root / rel)]
        return spec

    def create_module(self, spec):
        if (self.root / spec.name.replace(".", "/")).is_dir():
            return None
        m = MagicMock(name=spec.name)
        m.__path__, m.__spec__ = [], spec
        return m

    def exec_module(self, module):
        pass


def module(name, **attrs):
    m = sys.modules[name] = types.ModuleType(name)
    m.__path__ = []
    vars(m).update(attrs)
    return m


def typecheck(*a, **k):
    return lambda f: f


def instantiate(cfg, **kw):
    if cfg is None:
        return None
    cfg = dict(OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg)
    mod, name = cfg.pop("_target_").rsplit(".", 1)
    mod = {"nemo.collections.asr.modules": "nemo.collections.asr.modules.audio_preprocessing"}.get(mod, mod)
    return getattr(importlib.import_module(mod), name)(**(cfg | kw))


class Base(torch.nn.Module):
    """ModelPT（Lightning のモデル）の代わり。学習のくり返しは、呼ぶ側が行う"""

    def __init__(self, cfg=None, trainer=None):
        super().__init__()
        self._cfg, self._train_dl, self.logger, self.current_epoch, self.logged = cfg, None, None, 0, {}

    def log(self, name, value, *a, **k):
        self.logged[name] = float(value)

    @property
    def device(self):
        return next(self.parameters()).device


def setup(tmp: Path, numba=True):
    """NeMo の写しを tmp に作り、MassTTS のファイルで上書きして読み込めるようにする"""
    for f in REAL:
        (tmp / f).parent.mkdir(parents=True, exist_ok=True)
        if f not in REPLACED.values():
            shutil.copy(NEMO / f, tmp / f)
    for a, b in REPLACED.items():
        shutil.copy(MASS / "replace_files" / a, tmp / b)
    sys.meta_path.insert(0, Finder(tmp))
    core = dict(NeuralModule=torch.nn.Module, Loss=torch.nn.Module, typecheck=typecheck, Exportable=type("Exportable", (), {}), Dataset=torch.utils.data.Dataset, PretrainedModelInfo=MagicMock())
    module("nemo.core")
    for n in ("", ".common", ".module", ".dataset"):
        module("nemo.core.classes" + n, **core)
    module("nemo.utils", logging=MagicMock(), model_utils=types.SimpleNamespace(convert_model_config_to_dict_config=lambda c: c, maybe_update_config_version=lambda c: c))
    module("nemo.utils.decorators", experimental=lambda x: x)
    module("nemo.collections.tts.models.base", SpectrogramGenerator=Base, Vocoder=Base)
    module("hydra")
    module("hydra.utils", instantiate=instantiate)
    for n in ("pytorch_lightning", "pytorch_lightning.loggers", "pytorch_lightning.loggers.wandb", "pytorch_lightning.utilities", "wandb", "pydub", "pydub.exceptions", "braceexpand", "webdataset"):
        sys.modules[n] = MagicMock()
    sys.modules["pydub"] = None
    np.sctypes = {"int": [np.int8, np.int16, np.int32, np.int64], "float": [np.float16, np.float32, np.float64]}  # NumPy 2 でなくなった
    real = dataclasses.dataclass  # 既定値に dataclass を置く書き方は Python 3.11 からエラーになるので、ハッシュできるようにして通す
    dataclasses.dataclass = lambda c=None, **k: real(c, **(k | {"unsafe_hash": True} if c.__module__.startswith("nemo") else k)) if c else (lambda c: real(c, **k))
    try:
        if not numba:  # 行ごとに追えるように、helpers.py の MAS だけは機械語にせずに動かす。librosa は本物の numba を使う
            import librosa.effects
            import librosa.filters
            import numba as keep
            module("numba", jit=lambda *a, **k: a[0] if a and callable(a[0]) else lambda f: f, prange=range)
            importlib.import_module("nemo.collections.tts.parts.utils.helpers")
            sys.modules["numba"] = keep
        g = types.SimpleNamespace(**{k: importlib.import_module("nemo.collections." + v) for k, v in {
            "models": "tts.models.fastpitch", "hifigan": "tts.models.hifigan", "gen": "tts.modules.hifigan_modules", "helpers": "tts.parts.utils.helpers", "dataset": "tts.data.dataset", "tok": "common.tokenizers.text_to_speech.tts_tokenizers"}.items()})
    finally:
        dataclasses.dataclass = real
    return g


def cell(i: int) -> str:
    """train_demo.ipynb の i 番目のセル"""
    return "".join(json.loads((MASS / "train_demo.ipynb").read_text())["cells"][i]["source"])


def config(work: Path, **over):
    c = OmegaConf.load(MASS / "replace_files/fastpitch_align_v1.05.yaml")
    c.update({"train_dataset": str(work / "train.json"), "validation_datasets": str(work / "val.json"), "sup_data_path": str(work / "sup"), "bert_path": str(work / "bert")} | over)
    c.exp_manager.exp_dir = str(work)
    return c


def fastpitch(g, cfg):
    net = g.models.FastPitchModel(cfg.model)
    d = dict(cfg.model.train_ds.dataset)
    d.pop("_target_")
    for split in ("train", "val"):
        ds = g.dataset.TTSDataset(text_tokenizer=net.vocab, **d | {"manifest_filepath": d["manifest_filepath"].replace("train.json", split + ".json"), "sup_data_types": list(d["sup_data_types"])})
        setattr(net, "ds_" + split, ds)
    object.__setattr__(net, "_train_dl", types.SimpleNamespace(dataset=net.ds_train))
    return net


def vocoder(g):
    c = OmegaConf.load(WDIR / "nemo_zh_sfspeech/hifigan/model_config.yaml")
    net = Base()
    net.__class__ = type("HifiGanModel", (Base,), {k: vars(g.hifigan.HifiGanModel)[k] for k in ("forward", "convert_spectrogram_to_audio")})
    net.generator = instantiate(c.generator)
    w = torch.load(WDIR / "nemo_zh_sfspeech/hifigan/model_weights.ckpt", map_location="cpu", weights_only=True)
    net.generator.load_state_dict({k[10:]: v for k, v in w.items() if k.startswith("generator.")})
    return net.eval()


def sentences():
    """{番号: 漢字の文}。音声がある文だけ"""
    out = {}
    for line in (DATA / "content.txt").read_text(encoding="utf-8").splitlines():
        name, body = line.split("\t")
        if (DATA / "wav44" / name).exists():
            out[name[:-4]] = "".join(body.split()[::2])
    return out


def bert_model():
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    p = WDIR / "chinese-roberta-wwm-ext-large"
    return AutoTokenizer.from_pretrained(p), AutoModelForMaskedLM.from_pretrained(p, dtype=torch.float32).eval()


def wave(name):
    """録音を 22.05 kHz にし、前後の無音を切る"""
    import librosa
    import soundfile as sf
    x, sr = sf.read(DATA / "wav44" / (name + ".wav"), dtype="float32")
    x = librosa.resample(x, orig_sr=sr, target_sr=22050)
    _, (a, b) = librosa.effects.trim(x, top_db=40, frame_length=1024, hop_length=256)
    return np.clip(x[max(0, a - 1800):b + 1800], -1, 1)
