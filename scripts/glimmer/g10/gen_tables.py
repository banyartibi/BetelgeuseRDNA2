import re
src=open("ggml/src/ggml-common.h").read()
def extract(name):
    m=re.search(rf"{name}, \d+\)\s*(.*?)\nGGML_TABLE_END", src, re.S)
    body=m.group(1)
    vals=re.findall(r"0x[0-9a-fA-F]+|\d+", body)
    return vals
ks=extract("ksigns_iq2xs"); grid=extract("iq3xxs_grid")
print(len(ks), len(grid))
assert len(ks)==128 and len(grid)==256
with open("scripts/glimmer/g10/iq3_tables.cuh","w") as f:
    f.write("#pragma once\n#include <cstdint>\n// Extracted from ggml/src/ggml-common.h (ksigns_iq2xs, iq3xxs_grid); regen: scripts/glimmer/g10/gen_tables.py\n")
    f.write("static const uint8_t iq3_ksigns[128] = {")
    for i,v in enumerate(ks):
        if i%16==0: f.write("\n    ")
        f.write(f"{v},")
    f.write("\n};\n")
    f.write("static const uint32_t iq3_grid[256] = {")
    for i,v in enumerate(grid):
        if i%8==0: f.write("\n    ")
        f.write(f"{v}u,")
    f.write("\n};\n")
