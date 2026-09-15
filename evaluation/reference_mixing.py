"""整列済みの複数参照から減算する比較用コマンド。"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from voisolate.audio import Audio
from voisolate.mixing import ReferenceMixing


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--aligned-reference', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    target, sample_rate = sf.read(arguments.input, dtype='float32', always_2d=True)
    references: list[Audio] = []
    for path in arguments.aligned_reference:
        reference, reference_rate = sf.read(path, dtype='float32', always_2d=True)
        if reference_rate != sample_rate:
            raise ValueError('Aligned reference sample rates must match the input.')
        references.append(np.asarray(reference, dtype=np.float32))
    prediction = ReferenceMixing.fit(np.asarray(target, dtype=np.float32), references, sample_rate)
    # 比較元の波形を上書きせず、独立した保存先へ同じレートと音量の残差を出力する
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open('xb') as destination:
        sf.write(destination, target - prediction, sample_rate, format='WAV', subtype='FLOAT')
