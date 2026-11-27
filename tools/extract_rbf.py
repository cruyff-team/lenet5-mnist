"""Extract the original 7x12 RBF prototype bitmaps of Fig. 3 (page 9) of
LeCun et al. 1998 (lecun-01a.pdf). Each bitmap is a Flate-compressed inline image
(BI /W 7 /H 12 /BPC 8 /F/Fl /DP<</Predictor 15 /Columns 7>>) followed by its
character label drawn with "(c)Tj". We decode the PNG-predicted bytes directly.
Usage: python -I extract_rbf.py lecun-01a.pdf out.txt"""
import pypdf, sys, re, zlib
r = pypdf.PdfReader(sys.argv[1]); data = r.pages[8].get_contents().get_data()
def unpng(raw, w, h):
    rows, prev = [], [0]*w
    for y in range(h):
        f, line = raw[y*(w+1)], list(raw[y*(w+1)+1:(y+1)*(w+1)])
        for x in range(w):
            a = line[x-1] if x else 0; b = prev[x]; c = prev[x-1] if x else 0
            if f == 1: line[x] = (line[x]+a) & 255
            elif f == 2: line[x] = (line[x]+b) & 255
            elif f == 3: line[x] = (line[x]+(a+b)//2) & 255
            elif f == 4:
                p = a+b-c; pa, pb, pc = abs(p-a), abs(p-b), abs(p-c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[x] = (line[x]+pr) & 255
        rows.append(line); prev = line
    return rows
out = []; found = {}
for m in re.finditer(rb'(?<=\n)BI\n/CS/G\n/W 7\n/H 12\n[^\x00]*?\nID ', data):
    hdr = m.group(0); assert b'/W 7' in hdr and b'/H 12' in hdr and b'Predictor 15' in hdr
    d = zlib.decompressobj(); raw = d.decompress(data[m.end():]); rest = d.unused_data
    lab = re.search(rb'\((\.|[^)])\)Tj', rest).group(1)
    if lab in [str(i).encode() for i in range(10)]:
        found[int(lab)] = unpng(raw, 7, 12)
assert sorted(found) == list(range(10))
for k in range(10):
    vals = sorted({v for row in found[k] for v in row})
    out.append(f'digit {k}  (pixel values {vals}; # = dark = +1, . = light = -1)')
    out += [''.join('#' if v < 128 else '.' for v in row) for row in found[k]]
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
