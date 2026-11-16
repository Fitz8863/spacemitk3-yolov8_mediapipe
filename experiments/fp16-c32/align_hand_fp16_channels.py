"""Offline, deterministic conversion of the two verified FP16 hand models.

The normal C++ runtime does not import Python or ONNX. Original models are read
only; the generated .c32.onnx files retain the original FP32 I/O and FP16 math.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json

import numpy as np
import onnx
from onnx import helper, numpy_helper

SOURCES = {
    'hand_landmarks_detector.onnx': '4e907034d4ceec079320098bef8c28acd629d1a97754b3edf72d923030f3966c',
    'hand_landmarks_detector_batch2.onnx': 'ed746fd49ec60d793f23b829baf0cf1cf93d4ae7b2e1e2c1716d635506320278',
}


def convert(source, destination):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SOURCES[source.name]:
        raise ValueError(f'Unverified source model: {source.name} {digest}')
    model = onnx.load(source)
    weights = {tensor.name: tensor for tensor in model.graph.initializer}
    nodes, changes = [], []
    for node in model.graph.node:
        attributes = {value.name: helper.get_attribute_value(value) for value in node.attribute}
        target = node.op_type == 'Conv' and attributes.get('group') in (144, 240) and any(
            node.output[0].endswith(f'/depthwise_conv2d_{i}/depthwise') for i in (2, 3, 4))
        if not target:
            nodes.append(node)
            continue
        channels = attributes['group']
        aligned = (channels + 31) // 32 * 32
        extra = aligned - channels
        if extra != 16:
            raise ValueError('Unexpected depthwise channel padding')
        tag = f'fp16_align_{len(changes)}'
        original_weight = numpy_helper.to_array(weights[node.input[1]])
        if original_weight.dtype != np.float16 or original_weight.shape[:2] != (channels, 1):
            raise ValueError('Expected a constant FP16 depthwise convolution')
        added = []

        def tensor(suffix, value):
            name = tag + '_' + suffix
            added.append(numpy_helper.from_array(np.asarray(value), name))
            return name

        pads = tensor('pads', np.array([0, 0, 0, 0, 0, extra, 0, 0], np.int64))
        zero = tensor('zero', np.array(0, np.float16))
        padded = tag + '_input'
        nodes.append(helper.make_node('Pad', [node.input[0], pads, zero], [padded],
                                      name=tag + '_pad', mode='constant'))
        changed = copy.deepcopy(node)
        changed.input[0] = padded
        changed.input[1] = tensor('weights', np.pad(original_weight,
                                                   [(0, extra), (0, 0), (0, 0), (0, 0)]))
        if len(node.input) == 3:
            bias = numpy_helper.to_array(weights[node.input[2]])
            if bias.dtype != np.float16 or bias.shape != (channels,):
                raise ValueError('Unexpected depthwise bias')
            changed.input[2] = tensor('bias', np.pad(bias, [(0, extra)]))
        for attribute in changed.attribute:
            if attribute.name == 'group':
                attribute.i = aligned
        changed.output[0] = tag + '_output'
        nodes.append(changed)
        starts = tensor('starts', np.array([0], np.int64))
        ends = tensor('ends', np.array([channels], np.int64))
        axes = tensor('axes', np.array([1], np.int64))
        steps = tensor('steps', np.array([1], np.int64))
        nodes.append(helper.make_node('Slice', [changed.output[0], starts, ends, axes, steps],
                                      [node.output[0]], name=tag + '_slice'))
        model.graph.initializer.extend(added)
        changes.append(dict(name=node.name, channels=channels, aligned_channels=aligned,
                            kernel=list(original_weight.shape[2:])))
    if len(changes) != 3:
        raise ValueError('Expected exactly the three measured depthwise hotspots')
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, destination)
    return dict(source=source.name, source_sha256=digest, output=destination.name,
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(), changes=changes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=Path('models/hand'))
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.model_dir
    output.mkdir(parents=True, exist_ok=True)
    reports = [convert(args.model_dir / name, output / (Path(name).stem + '.c32.onnx'))
               for name in SOURCES]
    (output / 'channel-align32.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps(reports, indent=2))
