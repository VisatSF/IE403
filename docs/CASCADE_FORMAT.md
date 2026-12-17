# Cascade file format

The files `cascade_train.txt`, `cascade_val.txt`, and `cascade_test.txt` contain
one cascade per line. UTF-8 text is used, with exactly seven tab-separated
fields and no header:

| Position | Field | Type | Meaning |
|---:|---|---|---|
| 1 | `cascade_id` | string | AMiner paper ID of the original paper. |
| 2 | `start_node_id` | integer | ID of the original paper's first author, from `outp/author_id_map.tsv`. |
| 3 | `num_nodes` | nonnegative integer | Number of nodes listed in field 4. |
| 4 | `node_ids` | space-separated integers | All cascade author IDs, each taken from `outp/author_id_map.tsv`. |
| 5 | `edges` | space-separated triples, or `null` | Each directed edge is `source:target:weight`. Only edges from `outp/global_graph.txt` with both endpoints in field 4 are included. |
| 6 | `delta_s` | nonnegative integer | Raw growth, `|V^(t+Δt)| - |V^t|`. |
| 7 | `label` | finite float | `log2(delta_s + 1)`. |

For example, a line has this shape:

```text
paper_id<TAB>start_id<TAB>3<TAB>start_id other_id third_id<TAB>start_id:other_id:2 other_id:third_id:1<TAB>4<TAB>2.32192809489
```

The example above illustrates the syntax only; IDs and weights in generated
files are read from the project inputs. When there are no induced edges, field
5 is the literal `null`. Field 4 is still populated for a nonempty cascade.
The start node is the first author of the original paper and must appear in
field 4.

## Reader requirements

Split each line on tab and require exactly seven fields. Parse field 2 and the
tokens in field 4 as integers; verify that `num_nodes` equals the number of
field 4 tokens. Parse field 5 as `null` or triples separated by spaces, with
each triple split on `:` into integer source, integer target, and integer
weight. Parse fields 6 and 7 as integer and float. Check that every edge
endpoint belongs to the node list and that the label equals
`log2(delta_s + 1)` within floating-point tolerance.

The project includes a real 1,000-line example at
[`cascade_sample_1000.txt`](cascade_sample_1000.txt).
