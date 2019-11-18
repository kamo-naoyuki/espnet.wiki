Related: #533, #688, #736, #820,  #890, #942, #1012, #1188, #1230

- New framework to provide a trainer and command line interface #1188
- Kaldi-free #736
- Chainer-free #1230
- Discarding Json format to resolve #533
- And many refactoring  #820, #890, #942, #1012

This is just a draft and all items are NOT fixed. Welcome any comments, especially about the interface.


## Summary 
- I put espnet2/ and egs2/ 

## Hight light

## Highlights


### Simple example for new Task
- Create your `Task`

I designed new Trainer as "Task"-based, which comes from Fairseq originally.
Actually only the class name is inherited and I rejected Fairseq's idea in itself finally. 

See: https://github.com/kamo-naoyuki/espnet/tree/espnet2/espnet2/tasks

```python
class TypeA:
    def __init__(self, a: int=3): pass

class TypeB:
    def __init__(self, b: int=4): pass

class YourModel(torch.nn.Module):
    def __init(self, bar, e2e_param_a = 3, e2e_param_b = 4.2): pass
    def forward(x, input, input_lengths, output, output_lengths):
        ...
        return loss, stats, weight

class FooTask(BaseTask):
    @classmethod
    def add_arguments(cls, parser):
        parser.add_arguments('--bar', choices=['TypeA', 'TypeB'])
        parser.add_arguments('--bar_conf', action=NetstedDictAction)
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
        bar_conf = get_default_values(bar_class)
        e2e_conf = get_default_values(YourE2E)
        config['bar_conf'] = bar_conf
        config['e2e_conf'] = e2e_conf
        return config
    
    @classmethod
    def build_model(cls, args):
        bar_class = cls.get_bar_class(args.bar)
        bar = bar_class(**args.bar_conf)
        return YourE2E(bar=bar, **e2e_conf)
```

**Only this task class is allowed to handle argparse.Parser.add_arguments() and NameSpace object** for readability.

- Register your task to [train.py](https://github.com/kamo-naoyuki/espnet/blob/espnet2/espnet2/bin/train.py) as subparser
 
```python
def get_parser():
    ...
    parser.set_defaults(main=None)
    subparsers = parser.add_subparsers(dest='task')
    subparser = subparsers.add_parser('foo', ...)
    FooTask.add_arguments(subparser)
    subparser.set_defaults(main=FooTask.main)
    ...
    return parser
```

- Now you can get the following Command line interface:

```bash
# To show help message
% python -m espnet2.bin.train foo --help

# To print the configuration file in Yaml
% python -m espnet2.bin.train foo --print_config
bar: TypeA
bar_conf:
    a: 3
e2e_conf:
    e2e_param_a: 3
    e2e_param_b: 4.2

# You can bind any command-line-arguments to the yaml. "--bar_conf" is changed according to "--bar" 
% python -m espnet2.bin.train foo --print_config --bar TypeB
bar: TypeB
bar_conf:
    b: 4
e2e_conf:
    e2e_param_a: 3
    e2e_param_b: 4.2

# To give params to nested dicts
% python -m espnet2.bin.train foo --print_config --bar_conf a=10 --bar_conf b=4 --bar_conf c.d=4
bar: TypeA
bar_conf:
    a: 10
    b: 4
    c:
        d: 4
e2e_conf:
    e2e_param_a: 3
    e2e_param_b: 4.2

# To use configuration file
% python -m espnet2.bin.train foo --print_config > config.yaml
% python -m espnet2.bin.train foo --config config.yaml
```

### Data-IO: The flow of command-line args => mini-batch Iterator => DNN-Model

```bash
% python -m  espnet2.bin.train foo \
    --train_data_conf input.path=wav.scp \
    --train_data_conf input.type=sound \ 
    --train_data_conf output.path=token \
    --train_data_conf output.type=text_int
```

```python
dataset = Dataset(config=dict(input=dict(path="wav.scp", type="sound"),
                              output=dict(path="token", type="text_int")))
dataloader = DataLoader(dataset=dataset,  
                        batch_sampler=BatchSampler(batch_size=20, ...), ...)
model = YourModel(...)
for batch in dataloader:
    # batch looks like {'input': tensor, 'input_lengths': tensor, 'output': tensor, 'output_lengths': tensor}
    # tensor: (Batch, Length, Dim, ...)
    loss, stats = model(**batch)
```


## TODO
- [ ] Trainer
    - [x] Resume
    - [x] Matplotlib-based graph plotting
    - [ ] Tensorboard support (not my todo)
    - [ ] BatchSampler
        - [x] Constant-mini-batch, "seq" mode 
        - [ ] Batch-bin, Batch-frame sampler (not my todo)
    - [ ] Noam scheduler
- [ ] Averaging model files
- [ ] ASR task
    - [x] Recog tool based on v2
    - [x] Transformer
    - [ ] RNN
    - [ ] RNN-T
    - [ ] Multi-encoder 
- [ ] LM task
    - [ ] Transformer (not my todo)
    - [x] RNN 
- [ ] TTS task (not my todo)
- [ ] MT task (not my todo)
- [ ] ST task (not my todo)

# ESPNet2 development plan


## Branch

https://github.com/kamo-naoyuki/espnet/tree/espnet2

## Schedule


## Main changing

- Providing a framework to provide training program which can be used for all task we have, ASR, TTS, LM, MT, and ST.
- I created [espnet2](https://github.com/kamo-naoyuki/espnet/blob/espnet2/espnet2) and [egs2](https://github.com/kamo-naoyuki/espnet/blob/espnet2/egs2). "2" represents our decision for this direction.

## Why?

- There are too many ugly codes disregarding readability, extensibility, mentenacability, testability and etc. and the main reason to cause this situation is the duplicated codes by cut-and-paste. Thus we need a common framework
- We need more flexible Mini-Batch-Iterator for future development.
- It's better to separate the main recipes from the dependencies on Kaldi-binary and Chainer for userbility.

