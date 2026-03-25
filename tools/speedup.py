import re, sys

seq = open('/tmp/seq_times.txt').read()
gpu_knn    = open('/tmp/gpu_knn.txt').read()
gpu_approx = open('/tmp/gpu_approx.txt').read()
gpu_kmeans = open('/tmp/gpu_kmeans.txt').read()

def get(text, tag):
    m = re.search(r'\[' + tag + r'.*?\]\s+([\d.]+) ms', text)
    return float(m.group(1)) if m else None

parts = [
    ('KNN',        'KNN seq',        'KNN gpu',        gpu_knn),
    ('approx KNN', 'approx KNN seq', 'approx KNN gpu', gpu_approx),
    ('k-means',    'k-means seq',    'k-means gpu',    gpu_kmeans),
]

for lb, stag, gtag, gfile in parts:
    s = get(seq, stag)
    g = get(gfile, gtag)
    if s and g:
        print(f'{lb:<16} | {s:>8.1f} ms   | {g:>8.1f} ms   | {s/g:>6.1f}x')
    else:
        print(f'{lb:<16} | {str(s):>10}    | {str(g):>10}    | ERROR')