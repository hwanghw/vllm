"""Rebuild checkpoint-1017-tensors.json from the safetensors headers on the Hugging Face Hub (no weights are fetched).

Usage: python -I fetch_checkpoint_headers.py <out.json>

Each .safetensors file starts with an 8-byte little-endian header length N, then N bytes of JSON that list every
tensor's dtype, shape and byte range. Two HTTP range requests per file read only that header (about 85 KB per file,
48 files). The output groups tensors by name pattern (layer and expert numbers replaced by N) and also stores the
Hub API's own "safetensors" block, which is the published parameter count the page 09 script checks against.
"""
import collections
import json
import re
import struct
import sys
import urllib.request
from math import prod

REPO = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
REV = '08c8657f02291e11b6f6b63e0e16014f8e748518'


def get(url, rng=None):
    headers = {'User-Agent': 'codedocs-fetch'}
    if rng:
        headers['Range'] = f'bytes={rng[0]}-{rng[1]}'
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60).read()


def main(out_path):
    api = json.loads(get(f'https://huggingface.co/api/models/{REPO}/revision/{REV}'))
    files = sorted(s['rfilename'] for s in api['siblings'] if s['rfilename'].endswith('.safetensors'))
    tensors = {}
    for f in files:
        url = f'https://huggingface.co/{REPO}/resolve/{REV}/{f}'
        n = struct.unpack('<Q', get(url, (0, 7)))[0]
        for k, v in json.loads(get(url, (8, 8 + n - 1))).items():
            if k != '__metadata__':
                tensors[k] = (v['dtype'], v['shape'], v['data_offsets'][1] - v['data_offsets'][0])
    groups = collections.defaultdict(lambda: [0, 0])
    elements, nbytes = collections.Counter(), collections.Counter()
    for k, (dt, shape, nb) in tensors.items():
        g = groups[(re.sub(r'\.\d+\.', '.N.', k), dt, tuple(shape))]
        g[0] += 1
        g[1] += nb
        elements[dt] += prod(shape)
        nbytes[dt] += nb
    out = {
        'source': f'safetensors headers of {REPO} at revision {REV}, read with HTTP range requests '
                  '(first 8 bytes + header JSON of each of the 48 files); no tensor data fetched',
        'num_tensors': len(tensors),
        'elements_by_dtype': dict(elements),
        'bytes_by_dtype': dict(nbytes),
        'tensor_bytes_total': sum(nbytes.values()),
        'hub_api_safetensors': api.get('safetensors'),
        'patterns': [{'pattern': p, 'dtype': dt, 'shape': list(s), 'count': c, 'bytes': b}
                     for (p, dt, s), (c, b) in sorted(groups.items())],
    }
    with open(out_path, 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
