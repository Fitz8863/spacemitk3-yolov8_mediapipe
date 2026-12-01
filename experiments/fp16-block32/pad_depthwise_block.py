"""Generate an experimental batch2 FP16 graph; never used by the camera launcher."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

BATCH_SHA = "ed746fd49ec60d793f23b829baf0cf1cf93d4ae7b2e1e2c1716d635506320278"


def convert(source, output, layers):
    if hashlib.sha256(source.read_bytes()).hexdigest() != BATCH_SHA:
        raise ValueError("expected the original batch2 FP16 model")
    model = onnx.load(source)
    nodes = list(model.graph.node)
    weights = {t.name: t for t in model.graph.initializer}
    uses = {}
    for n in nodes:
        for inp in n.input:
            uses.setdefault(inp, []).append(n.name)
    changed = set()
    for i, dw in enumerate(nodes):
        match = [k for k in layers if dw.op_type == "Conv" and dw.output[0].endswith(f"/depthwise_conv2d_{k}/depthwise")]
        if not match:
            continue
        k = match[0]
        pre, clip1, _, clip2, post = nodes[i-2:i+3]
        chain = [pre, clip1, dw, clip2, post]
        if [n.op_type for n in chain] != ["Conv", "Clip", "Conv", "Clip", "Conv"]:
            raise ValueError("unexpected block")
        if any(a.output[0] != b.input[0] or uses[a.output[0]] != [b.name] for a,b in zip(chain, chain[1:])):
            raise ValueError("block has a branch")
        group = next(a for a in dw.attribute if a.name == "group")
        c = group.i
        if c not in (144, 240) or numpy_helper.to_array(weights[post.input[1]]).shape[1:] != (c,1,1):
            raise ValueError("unexpected channels or projection kernel")
        padded = (c+31)//32*32
        # Extra expansion and depthwise lanes are zero; projection ignores them.
        for n, idx, axis in [(pre,1,0),(pre,2,0),(dw,1,0),(dw,2,0),(post,1,1)]:
            w = numpy_helper.to_array(weights[n.input[idx]])
            if w.dtype != np.float16 or w.shape[axis] != c:
                raise ValueError("unexpected tensor")
            pads=[(0,0)]*w.ndim
            pads[axis]=(0,padded-c)
            key=f"block32_{k}_{n.op_type}_{i if n==dw else 'pre' if n==pre else 'post'}_{idx}"
            model.graph.initializer.append(numpy_helper.from_array(np.pad(w,pads),key))
            n.input[idx]=key
        group.i=padded
        changed.add(k)
    if changed != set(layers):
        raise ValueError("not all requested blocks matched")
    used = {v for n in nodes for v in n.input}
    initializers = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    # Intermediate shapes from the original graph can no longer describe the padded lanes.
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--layers",nargs="+",type=int,choices=(2,3,4),default=[2,3,4])
    args=parser.parse_args()
    convert(args.source,args.output,args.layers)
