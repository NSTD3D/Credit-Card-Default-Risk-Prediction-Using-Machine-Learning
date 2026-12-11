"""One-time repair for final_model.joblib ("XGBoostError: input stream corrupted").

What it does
  1. Reads the XGBoost buffer stored inside final_model.joblib and pulls out the "Model"
     part (the normal XGBoost model document), skipping the part that fails to load.
  2. Loads the whole bundle (preprocessing + XGBoost + threshold) with that patch.
  3. Saves it again using YOUR installed XGBoost, then checks the new file loads normally.
  4. Keeps the original as final_model_original.joblib and replaces final_model.joblib.

Run it from the folder that contains final_model.joblib:
    py -3.13 fix_model.py
"""
import shutil
import struct
import subprocess
import sys
from pathlib import Path

NUM = {b"i": (">b", 1), b"U": (">B", 1), b"I": (">h", 2), b"l": (">i", 4),
       b"L": (">q", 8), b"d": (">f", 4), b"D": (">d", 8)}
NOPAYLOAD = {b"T", b"F", b"Z", b"N"}


def _read_int(b, i):
    fmt, size = NUM[b[i:i + 1]]
    return struct.unpack(fmt, b[i + 1:i + 1 + size])[0], i + 1 + size


def _skip(b, i, typ=None):
    """Return the index just after the UBJSON value starting at i.
    If typ is given, the value has no type marker (item of a typed container)."""
    t = typ if typ is not None else b[i:i + 1]
    if typ is None:
        i += 1
    if t in NOPAYLOAD:
        return i
    if t in NUM:
        return i + NUM[t][1]
    if t == b"C":
        return i + 1
    if t in (b"S", b"H"):
        n, i = _read_int(b, i)
        return i + n
    if t in (b"[", b"{"):
        is_obj = t == b"{"
        ctype, count = None, None
        if b[i:i + 1] == b"$":
            ctype = b[i + 1:i + 2]
            i += 2
        if b[i:i + 1] == b"#":
            count, i = _read_int(b, i + 1)
        end = b"}" if is_obj else b"]"
        if count is not None:
            if not is_obj and ctype in NUM:
                return i + count * NUM[ctype][1]
            for _ in range(count):
                if is_obj:
                    n, i = _read_int(b, i)
                    i += n
                i = _skip(b, i, ctype)
            return i
        while b[i:i + 1] != end:
            if is_obj:
                n, i = _read_int(b, i)
                i += n
            i = _skip(b, i, ctype)
        return i + 1
    raise ValueError(f"unexpected UBJSON marker {t!r} at byte {i}")


def top_level_sections(buf):
    """Map key -> (start, end) for the top-level object of the buffer."""
    assert buf[:1] == b"{", "buffer does not start with a UBJSON object"
    i, out = 1, {}
    while buf[i:i + 1] != b"}":
        n, i = _read_int(buf, i)
        key = bytes(buf[i:i + n]).decode()
        i += n
        end = _skip(buf, i)
        out[key] = (i, end)
        i = end
    return out


def extract_model(buf):
    buf = bytes(buf)
    sec = top_level_sections(buf)
    if "Model" not in sec:
        raise ValueError(f"no 'Model' section, found {list(sec)}")
    s, e = sec["Model"]
    return buf[s:e]


def main():
    import joblib
    import xgboost as xgb

    here = Path(__file__).resolve().parent
    src = here / "final_model.joblib"
    tmp = here / "final_model_fixed.joblib"
    backup = here / "final_model_original.joblib"
    if not src.exists():
        sys.exit(f"Not found: {src}")

    def patched_setstate(self, state):
        model = extract_model(state["handle"])
        xgb.Booster.__init__(self)
        self.load_model(bytearray(model))
        for k, v in state.items():
            if k != "handle":
                self.__dict__[k] = v

    original = xgb.Booster.__setstate__
    xgb.Booster.__setstate__ = patched_setstate
    try:
        bundle = joblib.load(src)
    finally:
        xgb.Booster.__setstate__ = original
    print("Loaded bundle:", type(bundle).__name__, list(bundle.keys()) if isinstance(bundle, dict) else "")

    joblib.dump(bundle, tmp)

    # Verify in a fresh process with the normal, unpatched XGBoost
    check = ("import joblib; b = joblib.load(r'%s'); "
             "print('verified:', list(b.keys()) if isinstance(b, dict) else type(b))" % tmp)
    r = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-1500:])
        sys.exit("The re-saved file still fails to load, so final_model.joblib was NOT replaced.")

    if not backup.exists():
        shutil.copy2(src, backup)
    shutil.move(str(tmp), str(src))
    print("Done. final_model.joblib replaced (original kept as final_model_original.joblib).")


if __name__ == "__main__":
    main()
