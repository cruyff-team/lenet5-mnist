import pypdf,sys,re
r=pypdf.PdfReader(sys.argv[1]); data=r.pages[8].get_contents().get_data()
idx=[m.start() for m in re.finditer(rb'(?<![A-Za-z])BI(?![A-Za-z])',data)]
print(len(idx))
for i in idx[:3]+idx[16:18]:
    print(i, data[i:i+260])
