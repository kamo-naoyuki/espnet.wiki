- I implemented a class named as `Task` to provide a common framework for our DNN training.
    - You can consider it as a replacement of the current 
`espnet/bin/*`, `espnet/asr/*/asr.py:train()`, and the trainer part of chainer.
    - The all tasks we have, ASR, LM, TTS, ST, and MT, could be unified by this framework.
    - The name of `Task` comes from `FairseqTask`, but any dependencies on fairseq exist.
- I put this new framework and the example in [espnet2](espnet2) and [egs2](egs)
    - I created [egs2/an4/asr1](egs2/an4/asr1) for asr-transformer task and its decoding. The recipe may work already, but the result is odd, so they are still some bugs.
- This PR is just changing of the trainer part and `E2E` class, which is responsible for the definition of `loss`, so I believe that the core part of network structure. e.g. transformer, tacotoron, etc. could be used as they are with small modification to fit the new interface. 
- This is the first draft and all items are NOT fixed. Welcome any comments.

I'll take a short break and restart one or two weeks later. Please put any comments by that day.

## Related issues and PR

- Trainer: #1188
- Kaldi-free: Not using any kaldi-binary-tools in data preparation part #736
- Chainer-free: Independent from Chainer's trainer #1230
- Discarding Json format to resolve #533
- And many refactoring  #820, #890, #942, #1012

## Highlight
### Simple example for new Task


See: 

- [espnet2/bin](espnet2/bin)
- [espnet2/tasks](espnet2/tasks)
- [espnet2/asr/model.py](espnet2/asr/model.py)


```python
# espnet2.tasks.foo
class TypeA:
    def __init__(self, a: int=3): pass

class TypeB:
    def __init__(self, b: int=4): pass

class YourModel(torch.nn.Module):
    # This is almost equivalent class to the current "E2E" class.
    def __init(self, bar, e2e_param_a = 3, e2e_param_b = 4.2): pass
    def forward(x, input, input_lengths, output, output_lengths):
        ...
        # Model is responsible to return loss, and the other stats.
        return loss, stats, weight

class FooTask(BaseTask):
    # Task class is not allowed to have any instance-method. 
    @classmethod
    def add_arguments(cls, parser):
        parser.add_arguments('--bar', choices=['TypeA', 'TypeB'])
        parser.add_arguments('--bar_conf', action=NetstedDictAction)
        parser.add_arguments('--e2e_conf', action=NetstedDictAction)
        return parser

    @classmethod
    def get_bar_class(cls, name: str):
        if name.lower() == 'typea':
            return TypeA
        elif name.lower() == 'typeb':
            return TypeB

    @classmethod
    def get_default_config(cls):
        # This method is used for --print_config
        config = BaseTask.get_default_config()
        ...
        bar_class = cls.get_bar_class(args.bar)
        bar_conf = get_default_kwargs(bar_class)
        e2e_conf = get_default_kwargs(YourE2E)
        config['bar_conf'] = bar_conf
        config['e2e_conf'] = e2e_conf
        return config
    
    @classmethod
    def build_model(cls, args):
        bar_class = cls.get_bar_class(args.bar)
        bar = bar_class(**args.bar_conf)
        return YourModel(bar=bar, **e2e_conf)
``` 

```python
# espnet2.bin.foo
from espnet2.tasks.foo import FooTask
if __name__ == '__main__':
    FooTask.main()
```

Only each tasks have to do is `Task:build_model()` and the other all parts,
data-loading, training, evaluation, reporting, resuming, and etc. are inherited from `BaseTask`. 

I carefully designed `Task` class as not to be too abstracted for our requirements.
ESPNet has many tasks, but the differences are a few as the aspect of Trainer.
I also created this class as possible as simple and easy. I believe you can easily understand this new framework.

### Command line interface

```bash
# The common options for training are added by BaseTask
% python -m espnet2.bin.foo --optimizer adam --batch-size 256 ...
```

The most important feature is that you don't need explicitly 
to set options using `argparse.add_arguments()` 
for changeable class, `TypeA` and `TypeB`, because they are nested in `--bar_conf`.


```
# To give params to nested dicts
% python -m espnet2.bin.foo \
   --bar_conf a=10
   --optim_conf lr=0.1
```

You might worry how you can get to know what options exist because the nested options can't be shown by `--help`.
For this problem, I also implemented `--print_config` option.

```
# The default arguments of "TypeA" is automatically gathered ant printed there.
% python -m espnet2.bin.foo --print_config
bar: TypeA
bar_conf:
    a: 3
e2e_conf:
    e2e_param_a: 3
    e2e_param_b: 4.2
optim: adam
optim_conf:
    lr: 0.001
    betas:
    - 0.9
    - 0.999
    eps: 1.0e-08
    weight_decay: 0
    amsgrad: false
...

# You can also bind command-line-arguments to the yaml
# and "--bar_conf" is changed according to "--bar" 
% python -m espnet2.bin.foo --print_config --bar TypeB --optim adadelta
bar: TypeB
bar_conf:
    b: 4
e2e_conf:
    e2e_param_a: 3
    e2e_param_b: 4.2
optim: adadelta
optim_conf:
    lr: 1.0
    rho: 0.9
    eps: 1.0e-06
    weight_decay: 0
...

# To use configuration file
% python -m espnet2.bin.foo --print_config > config.yaml
% python -m espnet2.bin.foo --config config.yaml
```



### Data-IO: The flow of command-line args => mini-batch Iterator => DNN-Model
`BaseTask` also provides a common system of data-loading for each tasks.
I think this system could be used for almost all tasks,
thus `Task` class doesn't have the interface to define own iterator, such as `FooTask:build_iterator()`.

```bash
# --train_data_path_and_name_and_type can be repeated as you need and 
# it indicates inputting multiple features for your model.
% python -m  espnet2.bin.foo \
    --train_data_path_and_name_and_type=/some/path/wav.scp,input,sound \
    --train_data_path_and_name_and_type=/some/path/token_int,output,text_int
```
The above command indicates the following mini-batch.

```python
# The first element, /some/path/wav.scp, indicates the file path.
# The second element, input, specifies the dict-key of mini-batch. Any names can be used.
# The third element, sound, tells how to load the file.
dataset = ESPNetDataset([('/some/path/wav.scp','input','sound'), 
                         ('/some/path/token_int','output','text_int')])
data_loader = DataLoader(dataset=dataset, ...)
for batch in data_loader:
    # batch looks like {'input': tensor, 'input_lengths': tensor, 
    #                   'output': tensor, 'output_lengths': tensor}
    # Note that the sequence data are padded and concatenated to a Tensor,
    # so tensors named as `*_lengths` are automatically inserted to tell the original length.
    loss, stats, weight = model(**batch)
```

Note that you can freely add the loader class for your desired `type` to modify [espnet2/train/dataset.py](espnet2/train/dataset.py),
so this system is enough extensible.
Only the restriction is that the file-format must have key-value structure e.g. 

- kaldi-scp-like text
```
uttid_a /some/path/foo
uttid_b /some/path/bar
```
- HDF5
- NPZ


## TODO
- [ ] Trainer
    - [x] Resume
    - [x] The system of reporter
    - [x] Matplotlib-based graph plotting
    - [ ] Draw attention
    - [ ] Tensorboard support (not my todo)
    - [ ] BatchSampler
        - [x] Constant-mini-batch and "seq" mode 
        - [ ] Batch-bin and Batch-frame sampler (not my todo)
    - [x] The system of scheduler: just using pytorch scheduler
        - [ ] Noam scheduler
- [ ] Averaging model files
- [ ] ASR task
    - [x] Transformer
    - [x] Frontend part: STFT, Fbank, etc.
    - [ ] RNN
    - [ ] RNN-T
    - [ ] Multi-encoder
    - [x] Recognition tool based on v2 
- [ ] LM task
    - [ ] Transformer (not my todo)
    - [x] RNN 
    - [ ] A tool to calculate perplexity
- [ ] TTS task (not my todo)
- [ ] MT task (not my todo)
- [ ] ST task (not my todo)
- [ ] Test codes
- [ ] Distributed training: Very easy.