"""Minimal .xlsx sheet reader (no openpyxl here): rows of a named sheet as
lists of strings. Usage: xlsx_rows.py FILE SHEET [N]"""
import re
import sys
import zipfile
from xml.etree import ElementTree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def rows(path, sheet):
    z = zipfile.ZipFile(path)
    names = re.findall(r'<sheet [^>]*name="([^"]+)"', z.read("xl/workbook.xml").decode())
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        shared = ["".join(t.itertext()) for t in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
    root = ET.fromstring(z.read("xl/worksheets/sheet%d.xml" % (names.index(sheet) + 1)))
    for r in root.iter("{%s}row" % NS["m"]):
        out = []
        for c in r.findall("m:c", NS):
            v, t = c.find("m:v", NS), c.get("t")
            if t == "inlineStr":
                is_ = c.find("m:is", NS)
                out.append("".join(is_.itertext()) if is_ is not None else "")
            elif t == "s" and v is not None:
                out.append(shared[int(v.text)])
            else:
                out.append(v.text if v is not None else "")
        yield out


if __name__ == "__main__":
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    for i, r in enumerate(rows(sys.argv[1], sys.argv[2])):
        if i >= n:
            break
        print(r)
