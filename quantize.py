"""Reserved for P1-C: Post-Training Quantization (PTQ INT8, fbgemm).

Not implemented in P0. Will provide:
  - load fp32 best ckpt
  - prepare with fbgemm qconfig
  - calibrate on a small subset of train data
  - convert to int8
  - save quantized state for use by src/infer.py
"""

if __name__ == "__main__":
    raise NotImplementedError("P1-C placeholder. Implement after baseline.")
