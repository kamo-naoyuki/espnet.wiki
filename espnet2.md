# ESPNet2 development plan: The path to new Trainer


## Branch

https://github.com/kamo-naoyuki/espnet/tree/espnet2

## TODO

- [ ] Trainer
    - [x] Trainer design
    - [ ] BatchSampler
        - [x] constant batch-size
        - [ ] seq mode
        - [ ] batch_bin
        - [ ] batch_frame
    - [x] Reporter
    - [x] Graph for stats using Matplotlib 
    - [ ] Attention plot
    - [ ] Noam scheduler
- [ ] Model averaging for Transformer 
- [ ] Create ASR Task
    - [x] (Multi-channel) Transformer
    - [ ] (Multi channel) RNN
    - [ ] (Multi channel) RNN-T
    - [ ] (Multi channel) Multi encoder?
    - [ ] ASR Recognition tool
- [ ] Create LM Task
- [ ] Create TTS Task
    - [ ] Tacotron
- [ ] Test codes
- [ ] egs2/
    - [ ] Create new common codes for egs2/
    - [ ] Move all recipes

## Why?

- There are too many ugly codes disregarding readability, extensibility, mentenacability, testability and etc.
- We need more flexible Mini-Batch-Iterator future development.
- We also need to separate the main recipes from the dependencies on Kaldi-binary and Chainer for userbility.

## Main changing

- I created [espnet2/] and [egs2/]. "2" represents our decision for this direction.

## Highlights

### Designed new Trainer as "Task" based, which comes from Fairseq originally.

Actually only the class name is inherited and I rejected Fairseq's idea in itself finally. 
  - `Fairseq` looks slightly complicated to our requirements. I concluded there are no reason to dare to use fairseq because I could create more simple module for us.
  - It may be more convenient if EPSNet has its own Trainer. For research activity, we often need to modify Trainer, or some high level layers. Maybe it's not easy to touch it if that is an external module, for some reason, e.g. spiritual reason.

### Simple example for new Task

- Create your `Task`

```python
class TypeA:
    def __init__(self, a: int=3): pass

class TypeB:
    def __init__(self, b: int=4): pass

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
        config = BaseTask.get_default_config()
        ...
        bar_class = cls.get_bar_class(args.foo)
        bar_conf = get_default_values(bar_class)
        config['bar_conf'] = bar_conf
        return config
    
    @classmethod
    def build_model(cls, args):
        bar_class = cls.get_bar_class(args.bar)
        bar = bar_class(**args.bar_conf)
        return YourModel(bar=bar)
```

**Only this task class is allowed to handle argparse.Parser.add_arguments() and NameSpace object, which named as args typically, ** for readability.

- Register your task to `espnet2/bin/train.py` as subparser.
 
```python
def get_parser():
    ...
    parser.set_defaults(main=None)
    subparsers = parser.add_subparsers(dest='task')
    subparser = subparsers.add_parser('foo', ...)
    ASRTask.add_arguments(subparser)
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

# You can bind any command-line-arguments to the yaml
% python -m espnet2.bin.train foo --print_config --bar TypeB
bar: TypeB
bar_conf:
    b: 4

# To give params to nested dicts
% python -m espnet2.bin.train foo --print_config --bar_conf a=10 --bar_conf b=4 --bar_conf c.d=4
bar: TypeA
bar_conf:
    a: 10
    b: 4
    c:
        d: 4

# To use configuration file
% python -m espnet2.bin.train foo --print_config > config.yaml
% python -m espnet2.bin.train foo --config config.yaml
```

### Data-IO: The flow of command-line args to mini-batch Iterator to DNN-Model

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
    # batch looks like {'input': tensor, 'input_mask': tensor, 'output': tensor, 'output_mask': tensor}
    # tensor: (Batch, Length, Dim, ...)
    loss, stats = model(**batch)
```
