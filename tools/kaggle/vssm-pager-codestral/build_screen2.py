import base64, hashlib, lzma, sys
out = sys.argv[1]
blobs = {}
for name in sys.argv[3:] or ("screen_models.py", "big_rwkv7.py"):
    b = open(name, "rb").read().replace(bytes([13, 10]), bytes([10]))
    blobs[name] = (hashlib.sha256(b).hexdigest()[:16], base64.b64encode(lzma.compress(b)).decode())
    print(name, blobs[name][0])
emb = "\n".join(f"EMBED[{n!r}] = ({h!r}, {d!r})" for n, (h, d) in blobs.items())
tmpl = open(sys.argv[2]).read()
open(out, "w", newline="\n").write(tmpl.replace("#EMBED#", emb))
