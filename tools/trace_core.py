"""trace_vits.py と trace_bert.py の共通部分。実行した行ごとに変数の形と値を記録するトレーサ"""
import ast
import hashlib
import types
from pathlib import Path

import numpy as np
import torch

MAS = {}  # Cython の中は追えないので、前後の値をここに残す


def maximum_path_c(paths, values, t_ys, t_xs):
    """core.pyx と同じ手順の Python 版（Cython をビルドせずに済ませるため）"""
    MAS["before"] = values.copy()
    for path, value, t_y, t_x in zip(paths, values, t_ys, t_xs):
        index = t_x - 1
        for y in range(t_y):
            for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
                v_cur = -1e9 if x == y else value[y - 1, x]
                v_prev = (0. if y == 0 else -1e9) if x == 0 else value[y - 1, x - 1]
                value[y, x] += max(v_prev, v_cur)
        for y in range(t_y - 1, -1, -1):
            path[y, index] = 1
            if index != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
                index -= 1
    MAS["after"], MAS["path"] = values.copy(), paths.copy()


_stft = torch.stft  # 旧 API（実部・虚部を最後の軸に返す）を再現
torch.stft = lambda *a, **k: torch.view_as_real(_stft(*a, **(k | {"return_complex": True})))
torch.Tensor.cuda = lambda self, *a, **k: self

# ---- 行トレーサ ----
STMTS: dict[str, dict[int, tuple[int, list[str], list[str]]]] = {}


def stmt_map(fname: str):
    if fname not in STMTS:
        table = {}
        for node in ast.walk(ast.parse(Path(fname).read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.Return, ast.Expr)):
                tg = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AugAssign) else []
                outs = [n.id for t in tg for n in ast.walk(t) if isinstance(n, ast.Name) and n.id != "_"]
                # x.size() や x.dtype のように、形や型だけを見ているものは入力に数えない
                meta = {id(n.value) for n in ast.walk(node) if isinstance(n, ast.Attribute) and n.attr in ("size", "shape", "dtype", "device")}
                ins = [n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in meta]
                if isinstance(node, ast.AugAssign):
                    ins += outs
                split = any(t.end_lineno > node.lineno for t in tg)  # 代入先の組が複数行に分かれている文
                for ln in range(node.lineno, node.end_lineno + 1):
                    table[ln] = (node.lineno, list(dict.fromkeys(outs)), list(dict.fromkeys(ins)), split)
        STMTS[fname] = table
    return STMTS[fname]


def shape(v):
    if isinstance(v, float):
        return []
    if isinstance(v, (torch.Tensor, np.ndarray)):
        return list(v.shape)
    if isinstance(v, (list, tuple)) and v and all(isinstance(i, torch.Tensor) for i in v):
        return {"list": [list(i.shape) for i in v]}
    if isinstance(v, (list, tuple)) and v and all(isinstance(i, list) and i and isinstance(i[0], torch.Tensor) for i in v):
        return {"list": [list(j.shape) for i in v for j in i]}
    return None


class Values:
    """テンソルを画面に出せる大きさに間引き、1 バイトに丸めてためる。同じ中身は 1 度だけ持つ"""
    ROWS, COLS, LV, MAXL = 64, 240, 62, 8  # MAXL: 値まで残すリストの長さ

    def __init__(self, t_x, buf, extra=None):
        self.extra = extra or {}  # {長さ: 軸の名前}
        self.t_x, self.t_y, self.meta, self.buf, self.ids = t_x, None, [], buf, {}
        self.pending = []

    def add(self, v):
        if isinstance(v, (list, tuple)) and 0 < len(v) <= self.MAXL and all(isinstance(i, torch.Tensor) for i in v):
            return [self.add(i) for i in v]
        if isinstance(v, float):
            v = torch.tensor(v)
        if isinstance(v, np.ndarray):
            v = torch.from_numpy(v.copy())
        if not isinstance(v, torch.Tensor) or v.numel() == 0:
            return None
        if v.is_complex():
            v = torch.view_as_real(v)  # 実部と虚部を最後の軸に並べる
        a = v.detach().double().numpy()
        key = hashlib.blake2b(np.ascontiguousarray(a).tobytes() + str(a.shape).encode(), digest_size=12).digest()
        if key not in self.ids:
            self.ids[key] = len(self.pending)
            self.pending.append(a.astype(np.float32))  # T_y は推論の途中で決まるので、間引きは最後にまとめて行う
        return self.ids[key]

    def axis(self, n):
        if n == self.t_x:
            return "x"
        if n == 2 * self.t_x - 1:
            return "rel"
        if n in self.extra:
            return self.extra[n]
        return "y" if n >= self.t_y and n % self.t_y == 0 else ""

    def finish(self, t_y):
        self.t_y = t_y
        self.meta = [self.encode(a) for a in self.pending]

    def put(self, q):
        off = len(self.buf)
        self.buf += q.astype(np.uint8).tobytes()
        return off

    def encode(self, a):
        out = {"S": list(a.shape)}
        if a.ndim == 4 and a.shape[0] == 1 and a.shape[1] in (513, 1025) and a.shape[-1] == 2:  # 旧 API の STFT
            a, out["pl"] = np.moveaxis(a[0], -1, 0), ["実部", "虚部"]
        elif a.ndim == 4 and a.shape[0] == 1 and a.shape[-1] in (2, 3, 5, 7, 11) and not self.axis(a.shape[-2]):
            # 識別器 P の [1, ch, t/p, p]。1ch なら p 行に折り返したまま、多チャネルなら p 列を時間順に並べ直す
            a = a[0, 0].T if a.shape[1] == 1 else a[0].reshape(a.shape[1], -1)
            out["n"] = "折り返した p 列を縦に並べた" if a.shape[0] in (2, 3, 5, 7, 11) else "折り返しを戻して時間順に並べた"
            if a.shape[0] == 2:
                out["pl"] = ["1 列目", "2 列目"]
        return out | self.reduce(a)

    def reduce(self, a):
        while a.ndim > 1 and a.shape[0] == 1:
            a = a[0]
        if a.ndim == 2 and a.shape[-1] == 1 and not self.axis(a.shape[0]):  # 時間によらない 1 本のベクトル（話者など）
            a = a[:, 0]
        lo, hi = float(a.min()), float(a.max())
        g = lambda v: float(f"{v:.4g}")
        if a.size == 1:
            return {"k": "scalar", "v": g(lo)}
        if lo == hi:
            return {"k": "const", "v": g(lo)}
        st = [g(lo), g(hi), g(a.mean()), g(a.std())]
        tr = False
        if a.ndim >= 2 and (self.axis(a.shape[-1]) == "" and self.axis(a.shape[-2]) or self.axis(a.shape[-2]) == "y" and self.axis(a.shape[-1]) != "y"):
            a, tr = np.swapaxes(a, -1, -2), True  # 時間を横軸にそろえる
        if a.ndim == 1:
            a = a[None]
        if a.ndim > 3 or (a.ndim == 3 and a.shape[0] > 4):
            return {"k": "skip", "st": st}
        rows, cols = a.shape[-2:]
        out = {"st": st, "R": rows, "C": cols, "ax": self.axis(cols), "ay": self.axis(rows)}
        if tr:
            out["tr"] = 1
        if a.ndim == 2 and rows <= 2:  # 1〜2 本の系列は折れ線。長い波形は区間ごとの最小・最大
            enc = lambda v: np.round((v - lo) / (hi - lo) * 255)
            if cols <= 480:
                return out | {"k": "line", "c": cols, "r": rows, "o": self.put(enc(a))}
            edge = np.linspace(0, cols, 481).astype(int)
            mn = np.stack([a[:, i:j].min(1) for i, j in zip(edge, edge[1:])], 1)
            mx = np.stack([a[:, i:j].max(1) for i, j in zip(edge, edge[1:])], 1)
            return out | {"k": "wave", "c": 480, "r": rows, "o": self.put(enc(np.concatenate([mn, mx])))}
        if a.ndim == 2:
            a = a[None]
        lim = 160 if out["ay"] else self.ROWS
        if rows > lim:
            a = a[:, np.linspace(0, rows - 1, lim).round().astype(int)]
        if cols > self.COLS and out["ax"] != "rel":
            edge = np.linspace(0, cols, self.COLS + 1).astype(int)
            seg = [a[..., i:j] for i, j in zip(edge, edge[1:])]  # 区間の中で絶対値が最大の値を残す
            a = np.stack([np.take_along_axis(s, np.abs(s).argmax(-1)[..., None], -1)[..., 0] for s in seg], -1)
        m = float(np.percentile(np.abs(a), 99.5)) or float(np.abs(a).max())
        if lo < 0 and (a < 0).mean() > .95:  # ほぼ負の値だけ（対数など）。0 を中心にすると片側の色しか使わないので、範囲いっぱいに割り当てる
            z, m = (float(v) for v in np.percentile(a, [.5, 99.5]))
            if z == m:
                z, m = lo, hi
            out |= {"k": "seq", "z": g(z), "m": g(m)}
            q = np.round(np.clip((a - z) / (m - z), 0, 1) * self.LV)
        elif lo >= 0:
            out |= {"k": "seq", "m": g(m)}
            q = np.round(np.clip(a / m, 0, 1) * self.LV)
        else:
            out |= {"k": "div", "m": g(m)}
            q = np.round((np.clip(a / m, -1, 1) + 1) / 2 * self.LV)
        return out | {"p": a.shape[0], "r": a.shape[1], "c": a.shape[2], "o": self.put(q)}



class BandValues(Values):
    """4 つの帯域に分かれた波形とスペクトログラムを、帯域ごとに並べて見せる"""
    BANDS = ["帯域 1（低い音）", "帯域 2", "帯域 3", "帯域 4（高い音）"]

    def encode(self, a):
        S = list(a.shape)
        if a.ndim == 4 and S[0] == 4 and S[-1] == 2:  # 帯域ごとの STFT。[4, 周波数, 時刻, 実部・虚部]
            return {"S": S, "pl": ["実部", "虚部"], "n": "いちばん低い帯域だけを表示"} | self.reduce(np.moveaxis(a[0], -1, 0))
        if a.ndim == 4 and S[:2] == [1, 4] and S[2] > 1:
            return {"S": S, "pl": self.BANDS} | self.reduce(a)
        if a.ndim == 3 and S[0] == 4 and S[1] > 4:  # [4, 周波数, 時刻]。[4, 時刻, 周波数] は向きをそろえる
            a, t = (np.swapaxes(a, 1, 2), {"tr": 1}) if S[2] in self.extra.get("bins", ()) else (a, {})
            return {"S": S, "pl": self.BANDS} | self.reduce(a) | t
        n = [i for i in S if i != 1]
        if len(n) == 2 and n[0] == 4 and n[1] >= 60 and S[-1] == n[1]:
            q, ax = a.reshape(4, 1, -1), self.axis(n[1])
            lo, hi, g = float(a.min()), float(a.max()), lambda v: float(f"{v:.4g}")
            if lo == hi:
                return {"S": S} | self.reduce(a)
            out = {"S": S, "pl": self.BANDS, "st": [g(lo), g(hi), g(a.mean()), g(a.std())], "R": 4, "C": n[1], "ax": ax, "ay": "", "p": 4, "r": 1}
            enc = lambda v: np.round((v - lo) / (hi - lo) * 255)
            if n[1] <= 480:
                return out | {"k": "line", "c": n[1], "o": self.put(enc(q))}
            edge = np.linspace(0, n[1], 481).astype(int)
            mn, mx = (np.stack([getattr(q[..., i:j], f)(-1) for i, j in zip(edge, edge[1:])], -1) for f in ("min", "max"))
            return out | {"k": "wave", "c": 480, "o": self.put(enc(np.concatenate([mn, mx], 1)))}
        return super().encode(a)


class Tracer:
    def __init__(self, names, values, root, again=("net_d",)):
        """root=記録するソースの場所, again=1 step で 2 回以上通るので、回ごとに番号を付けて記録するモジュール"""
        self.names, self.data, self.frames, self.values, self.root, self.again = names, {}, {}, values, str(root), again

    def vals(self, pairs):
        return {k: i for k, v in pairs if (i := self.values.add(v)) is not None} if self.values else None

    def mod_of(self, frame):
        while frame:
            s = frame.f_locals.get("self")
            if id(s) in self.names:
                return self.names[id(s)]
            frame = frame.f_back
        return ""

    def finish(self, frame, ret=None):
        st = self.frames[frame]
        if st["cur"] is None:
            return
        line, outs, ins, _ = st["cur"]
        o = {k: s for k in outs if (s := shape(frame.f_locals.get(k))) is not None}
        vo = self.vals((k, frame.f_locals.get(k)) for k in outs)
        if ret is not None:
            rs = ret if isinstance(ret, tuple) else (ret,)
            o = {f"return[{i}]" if len(rs) > 1 else "return": s for i, r in enumerate(rs) if (s := shape(r)) is not None}
            vo = self.vals((f"return[{i}]" if len(rs) > 1 else "return", r) for i, r in enumerate(rs))
        rec = {"in": st["ins"], "out": o}
        if self.values:
            rec |= {"vi": st["vi"], "vo": vo}
        st["rec"].setdefault(str(line), []).append(rec)
        st["cur"] = None

    def __call__(self, frame, event, arg):
        fn = frame.f_code.co_filename
        if not fn.startswith(self.root) or frame.f_code.co_name.startswith("<") or frame.f_code.co_name == "clip_grad_value_":
            return None
        key = f"{self.mod_of(frame)}|{frame.f_code.co_qualname}"
        if key in self.data:  # モジュールの 2 回目以降は記録しない。補助関数は層ごとに呼ばれるので #1, #2 … と番号を付ける
            k = next((i for i in range(1, 16) if f"{key}#{i}" not in self.data), None)
            # 識別器は 1 step で何度も通る（更新 2 回 × 本物・生成）ので、それも番号で分ける
            if k is None or key.endswith(".forward") and not key.startswith(self.again):
                return None
            key = f"{key}#{k}"
        self.data[key] = rec = {}
        self.frames[frame] = {"rec": rec, "cur": None, "ins": {}, "moved": False}
        table = stmt_map(fn)

        def local(fr, ev, a):
            st = self.frames[fr]
            if ev == "line":
                cur = table.get(fr.f_lineno)
                if st["cur"] is not None and cur is not None and cur[0] == st["cur"][0]:
                    # 複数行の文は「続きの行 → 先頭の行」と行き来してから代入されるので、終わりと数えない
                    if cur[3]:  # 右辺の行 → 先頭の行 → 代入先の行と進む
                        return local
                    if fr.f_lineno != cur[0]:
                        st["moved"] = True
                        return local
                    if st["moved"]:
                        st["moved"] = False
                        return local
                st["moved"] = False
                self.finish(fr)
                if cur is not None:
                    st["cur"] = cur
                    st["ins"] = {k: s for k in cur[2] if (s := shape(fr.f_locals.get(k))) is not None}
                    st["vi"] = self.vals((k, fr.f_locals.get(k)) for k in cur[2])
            elif ev == "return":
                self.finish(fr, a)
                del self.frames[fr]
            return local
        return local


def describe(root, prefix=""):
    """モジュール名 → クラス・パラメータ形・引数表示"""
    out = {}
    for name, m in root.named_modules():
        full = (prefix + name).strip(".")
        own = {}
        for k, p in m.named_parameters(recurse=False):
            own[k] = list(p.shape)
        out[full] = {"cls": type(m).__name__, "repr": m.extra_repr(), "own": own,
                     "params": sum(p.numel() for p in m.parameters())}
    return out


def ns(d):
    return types.SimpleNamespace(**{k: ns(v) if isinstance(v, dict) else v for k, v in d.items()})
