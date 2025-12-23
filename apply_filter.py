import numpy as np

def apply_filter(x:np.ndarray, a:tuple, b:tuple):
  """
  Apply an IIR lowpass filter with coefficients in a and b
  """
  if not np.isclose(a[0], 1.0):
    raise("Not normalized!")
  x_padded = np.pad(x,(len(a) - 1, 0))
  y = np.zeros(x_padded.shape, dtype=np.float32)
  
  for n in range(len(a) - 1, x_padded.size):
    for k, a_n in enumerate(a):
      y[n] -= a_n*y[n-k]

    for k, b_n in enumerate(b):  
      y[n] += b_n*x_padded[n-k] 
  
  y = y[(len(a) - 1):]

  return y