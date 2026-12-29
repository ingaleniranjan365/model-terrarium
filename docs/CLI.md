# Command reference

Generated from each command's `--help` by `tools/gen_cli_docs.py`; run it again after changing an option.

`trace`, `prove`, `links record` and `links batch` take `--preset tiny` to run on a small random model with no download ([running locally](RUNNING.md)).

## `model-terrarium`

```text
usage: model-terrarium [-h] {trace,prove,links} ...

model-terrarium trace "The Eiffel Tower is in"        # what fired, layer by layer, and what pushed the prediction
model-terrarium prove "The Eiffel Tower is in" --top 5   # switch the top features off: does the prediction drop?
model-terrarium links --help                             # store what drove answers across many prompts, and query it

positional arguments:
  {trace,prove,links}
    trace              what fired at each layer and what pushed the prediction
    prove              switch features off and compare with random controls
    links              store what drove answers across many prompts, and query
                       it (model-terrarium links --help)

options:
  -h, --help           show this help message and exit
```

## `model-terrarium trace`

```text
usage: model-terrarium trace [-h] [--preset {gemma-2-2b,gpt2-small,tiny}]
                             [--layers LAYERS] [--target TARGET] [--top TOP]
                             [--offline] [--otlp OTLP] [--timings TIMINGS]
                             prompt

positional arguments:
  prompt

options:
  -h, --help            show this help message and exit
  --preset {gemma-2-2b,gpt2-small,tiny}
                        model and SAEs (tiny: a random model with no download,
                        for trying the commands)
  --layers LAYERS       comma-separated layers to read (default: all the
                        preset has SAEs for)
  --target TARGET       the next token to explain (default: the model's top
                        prediction)
  --top TOP             features per layer (trace) or in total (prove)
  --offline             no Neuronpedia labels except cached ones
  --otlp OTLP           also send the trace to this OTLP endpoint, e.g.
                        http://localhost:4318
  --timings TIMINGS     layer timings JSON from experiments/time_layers.py for
                        estimated span lengths (default:
                        $MODEL_TERRARIUM_TIMINGS or ~/.model-
                        terrarium/layer_timings.json if present; 'none' for
                        synthetic 1 ms spans)
```

## `model-terrarium prove`

```text
usage: model-terrarium prove [-h] [--preset {gemma-2-2b,gpt2-small,tiny}]
                             [--layers LAYERS] [--target TARGET] [--top TOP]
                             [--offline] [--features FEATURES]
                             prompt

positional arguments:
  prompt

options:
  -h, --help            show this help message and exit
  --preset {gemma-2-2b,gpt2-small,tiny}
                        model and SAEs (tiny: a random model with no download,
                        for trying the commands)
  --layers LAYERS       comma-separated layers to read (default: all the
                        preset has SAEs for)
  --target TARGET       the next token to explain (default: the model's top
                        prediction)
  --top TOP             features per layer (trace) or in total (prove)
  --offline             no Neuronpedia labels except cached ones
  --features FEATURES   L:id,L:id to switch off (default: the trace's top by
                        attribution)
```

## `model-terrarium links`

```text
usage: model-terrarium links [-h] {record,batch,top,component,run,view} ...

model-terrarium links record "When Mary and John went to the store, John gave a drink to" --db runs.sqlite --wrong " John"
    model-terrarium links batch prompts.tsv --db runs.sqlite
    model-terrarium links top --db runs.sqlite --kind head
    model-terrarium links component "head 9.9" --db runs.sqlite
    model-terrarium links run 1 --db runs.sqlite [--otlp http://localhost:4318]
    model-terrarium links view --db runs.sqlite --out viewer.html    # one static HTML page to browse the store

positional arguments:
  {record,batch,top,component,run,view}
    record              run one prompt and store it
    batch               run every prompt in a file
    top                 components that were a top push in the most runs
    component           every run where one component mattered
    run                 one run's linked objects
    view                write one self-contained HTML page to browse the store

options:
  -h, --help            show this help message and exit
```

## `model-terrarium links record`

```text
usage: model-terrarium links record [-h] --db DB [--preset PRESET]
                                    [--answer ANSWER] [--wrong WRONG]
                                    [--top TOP] [--prove-top PROVE_TOP]
                                    [--controls CONTROLS] [--features]
                                    [--labels] [--means-from FILE]
                                    prompt

positional arguments:
  prompt

options:
  -h, --help            show this help message and exit
  --db DB               SQLite file to add to (created if missing)
  --preset PRESET       gpt2-small, gemma-2-2b, or tiny (no download)
  --answer ANSWER       the token to explain (default: the model's top
                        prediction)
  --wrong WRONG         a wrong token: the metric becomes logit(answer) -
                        logit(wrong)
  --top TOP             heads whose attention (reads) is stored per run
  --prove-top PROVE_TOP
                        biggest heads and neurons per run to prove by
                        switching off
  --controls CONTROLS   random same-layer components per proof
  --features            also store SAE features (downloads the preset's SAEs)
  --labels              fetch Neuronpedia labels for stored features
  --means-from FILE     reference prompts, one per line, for mean ablation
                        instead of zeroing (fairer to early components). Same
                        token count as the recorded prompts gives per-position
                        means; otherwise one mean over all positions
```

## `model-terrarium links batch`

```text
usage: model-terrarium links batch [-h] --db DB [--preset PRESET] [--top TOP]
                                   [--prove-top PROVE_TOP]
                                   [--controls CONTROLS] [--features]
                                   [--labels] [--means-from FILE]
                                   file

positional arguments:
  file                  one prompt per line, optionally TAB answer TAB wrong-
                        answer

options:
  -h, --help            show this help message and exit
  --db DB               SQLite file to add to (created if missing)
  --preset PRESET       gpt2-small, gemma-2-2b, or tiny (no download)
  --top TOP             heads whose attention (reads) is stored per run
  --prove-top PROVE_TOP
                        biggest heads and neurons per run to prove by
                        switching off
  --controls CONTROLS   random same-layer components per proof
  --features            also store SAE features (downloads the preset's SAEs)
  --labels              fetch Neuronpedia labels for stored features
  --means-from FILE     reference prompts, one per line, for mean ablation
                        instead of zeroing (fairer to early components). Same
                        token count as the recorded prompts gives per-position
                        means; otherwise one mean over all positions
```

## `model-terrarium links top`

```text
usage: model-terrarium links top [-h] --db DB [--kind KIND] [--within WITHIN]

options:
  -h, --help       show this help message and exit
  --db DB
  --kind KIND      head, neuron or feature
  --within WITHIN  count runs where it was among this many biggest pushes
```

## `model-terrarium links component`

```text
usage: model-terrarium links component [-h] --db DB spec

positional arguments:
  spec        e.g. "head 9.9" or "neuron 6.330"

options:
  -h, --help  show this help message and exit
  --db DB
```

## `model-terrarium links run`

```text
usage: model-terrarium links run [-h] --db DB [--otlp OTLP] id

positional arguments:
  id           run id, as printed by record and batch

options:
  -h, --help   show this help message and exit
  --db DB
  --otlp OTLP  also send the run as a trace to this OTLP endpoint
```

## `model-terrarium links view`

```text
usage: model-terrarium links view [-h] --db DB [--out OUT] [--title TITLE]

options:
  -h, --help     show this help message and exit
  --db DB
  --out OUT      HTML file to write
  --title TITLE  page title (default: the database file name)
```
