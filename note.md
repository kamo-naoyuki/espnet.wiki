I didn't noticed espnet uses deterministic mode by default.

About inference,  we should set deterministic on just in case, though probably cudnn deterministic is only related to backward computation and ctc loss (I don't know why ctc has non-deterministic op...).

Umm, I understand what you said, but I'm still not sure. 

The performance difference is dependent on the model architecture and GPU device,
(I don't know the detail)
e.g. tesla-k80 seems to have no gap, but for geforce rtx2080ti, the difference is quite large not to ignore. I did benchmark for it a few just before and the difference 

```python
```
```