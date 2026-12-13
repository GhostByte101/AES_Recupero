# Maheen's update
 
Setup is done and everything works on my laptop.
 
- **GPU:** RTX 4050 Laptop (6.4 GB), PyTorch cu126, CUDA works
- **ge.py self-test:** passed
- **Data hashes:** all three .h5 files match the status doc
 
## Timing (fp32, what train.py actually uses)
- 80 ms/step, about 18 s/epoch, about 23 min for 75 epochs
- Peak VRAM 1.11 GB
- (bfloat16 would be 54 ms/step, but train.py is fp32 only)
 
## MLP check (desync0, seed 100)
```
selected epoch 198 (by validation ge)
GE @100 traces 8.4 | @1000 0.0 | @10000 0.0 | traces to GE=0: 1272
saved mlp_desync0_seed100  (train time 3.2 min)
```
Matches what we expected (about 8 at 100 traces, 0 by 1000). Abdullah, yours should be close but not identical, since different GPUs round a bit differently.
 
## Next
Starting the desync100 MLP grid, then the aggregate and plot scripts. Waiting on the freeze before any CNN runs.
 