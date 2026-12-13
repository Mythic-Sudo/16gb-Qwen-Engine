static const char* QE_TENSOR_MAP_DEF = R"QEMAP(# Tensor and metadata mapping for the engine. Original file.
#
# The engine never hard-codes a tensor name or metadata key in its math. Everything goes through
# this table, so adapting to the real qwen4exp GGUF means editing this file (or passing
# --map other.map), not the code. Round 1's dump shows the real names.
#
# Lines:
#   key  <name>  <candidate>|<candidate>...    metadata key; {arch} = general.architecture
#   role <name>  <candidate>|<candidate>...    tensor; {L} = layer number
#   opt  <name>  <value>                       math option (see arch.cpp for meanings)
# The first candidate that exists in the file wins. A role that resolves nowhere is "absent".
# At load, any tensor in the file that no role claimed is listed, and the engine refuses to run
# unless --allow-unmapped is given: an unused tensor almost always means unimplemented math.

key n_layer        {arch}.block_count
key n_embd         {arch}.embedding_length
key n_head         {arch}.attention.head_count
key n_head_kv      {arch}.attention.head_count_kv
key head_dim_k     {arch}.attention.key_length
key head_dim_v     {arch}.attention.value_length
key rms_eps        {arch}.attention.layer_norm_rms_epsilon
key rope_base      {arch}.rope.freq_base
key rope_dims      {arch}.rope.dimension_count
key n_expert       {arch}.expert_count
key n_expert_used  {arch}.expert_used_count
key expert_ff      {arch}.expert_feed_forward_length
key shared_ff      {arch}.expert_shared_feed_forward_length
key ssm_conv       {arch}.ssm.conv_kernel
key ssm_dk         {arch}.ssm.state_size
key ssm_nk         {arch}.ssm.group_count
key ssm_nv         {arch}.ssm.time_step_rank
key ssm_inner      {arch}.ssm.inner_size
key full_every     {arch}.full_attention_interval
key n_ctx_train    {arch}.context_length
key hc_n           {arch}.hyper_connection.expansion|{arch}.hc.expansion|{arch}.hyper_connections
key ple_dim        {arch}.embedding_length_per_layer_input|{arch}.per_layer_input_dim

role tok_embd      token_embd.weight
role out_norm      output_norm.weight
role output        output.weight
role attn_norm     blk.{L}.attn_norm.weight
role ffn_norm      blk.{L}.post_attention_norm.weight|blk.{L}.ffn_norm.weight

# full (softmax) attention
role wq            blk.{L}.attn_q.weight
role wk            blk.{L}.attn_k.weight
role wv            blk.{L}.attn_v.weight
role wo            blk.{L}.attn_output.weight
role q_norm        blk.{L}.attn_q_norm.weight
role k_norm        blk.{L}.attn_k_norm.weight

# gated delta-net (linear attention)
role ssm_qkv       blk.{L}.attn_qkv.weight|blk.{L}.ssm_qkv.weight
role ssm_qkvz      blk.{L}.ssm_in.weight|blk.{L}.attn_qkvz.weight
role ssm_z         blk.{L}.attn_gate.weight|blk.{L}.ssm_z.weight
role ssm_ba        blk.{L}.ssm_ba.weight
role ssm_beta      blk.{L}.ssm_beta.weight
role ssm_alpha     blk.{L}.ssm_alpha.weight
role ssm_conv      blk.{L}.ssm_conv1d.weight
role ssm_conv_b    blk.{L}.ssm_conv1d.bias
role ssm_dt        blk.{L}.ssm_dt.bias|blk.{L}.ssm_dt
role ssm_a         blk.{L}.ssm_a|blk.{L}.ssm_a_log
role ssm_norm      blk.{L}.ssm_norm.weight
role ssm_out       blk.{L}.ssm_out.weight

# mixture of experts
role router        blk.{L}.ffn_gate_inp.weight
role exp_gate      blk.{L}.ffn_gate_exps.weight
role exp_up        blk.{L}.ffn_up_exps.weight
role exp_gate_up   blk.{L}.ffn_gate_up_exps.weight
role exp_down      blk.{L}.ffn_down_exps.weight
role sh_gate       blk.{L}.ffn_gate_shexp.weight
role sh_up         blk.{L}.ffn_up_shexp.weight
role sh_down       blk.{L}.ffn_down_shexp.weight
role sh_gate_inp   blk.{L}.ffn_gate_inp_shexp.weight
# dense FFN (layers without experts, if any)
role ffn_gate      blk.{L}.ffn_gate.weight
role ffn_up        blk.{L}.ffn_up.weight
role ffn_down      blk.{L}.ffn_down.weight

# hyper-connections (form unconfirmed; see arch.cpp HC section)
role hc_attn_static  blk.{L}.hc_attn.static|blk.{L}.attn_hc_static.weight
role hc_attn_dyn     blk.{L}.hc_attn.dynamic|blk.{L}.attn_hc_dynamic.weight
role hc_attn_scale   blk.{L}.hc_attn.scale|blk.{L}.attn_hc_scale.weight
role hc_attn_norm    blk.{L}.hc_attn.norm|blk.{L}.attn_hc_norm.weight
role hc_ffn_static   blk.{L}.hc_ffn.static|blk.{L}.ffn_hc_static.weight
role hc_ffn_dyn      blk.{L}.hc_ffn.dynamic|blk.{L}.ffn_hc_dynamic.weight
role hc_ffn_scale    blk.{L}.hc_ffn.scale|blk.{L}.ffn_hc_scale.weight
role hc_ffn_norm     blk.{L}.hc_ffn.norm|blk.{L}.ffn_hc_norm.weight
role hc_out          hc_out.weight|output_hc.weight

# per-layer embeddings (form unconfirmed; see arch.cpp PLE section)
role ple_embd        per_layer_token_embd.weight
role ple_model_proj  per_layer_model_proj.weight
role ple_proj_norm   per_layer_proj_norm.weight
role ple_gate        blk.{L}.inp_gate.weight|blk.{L}.ple_gate.weight
role ple_proj        blk.{L}.proj.weight|blk.{L}.ple_proj.weight
role ple_post_norm   blk.{L}.post_norm.weight|blk.{L}.ple_post_norm.weight

# math options (auto = decide from the tensors at load and log the decision)
opt norm_plus_one     auto       # RMSNorm weight stored zero-centered (apply 1+w): auto|yes|no
opt q_gate            auto       # attention output gate packed in wq: auto|per_head|split|no
opt rope_style        neox       # neox (rotate halves) | adjacent (rotate pairs)
opt qkv_layout        flat       # delta-net conv channels: flat [q|k|v] | grouped (per k head)
opt ba_layout         flat       # beta/alpha rows: flat [b|a] | grouped (per k head [b..,a..])
opt vhead_map         interleave # v head h uses k head: interleave (h / ratio) | tile (h % nk)
opt ssm_a             auto       # stored A (negative) or A_log: auto|a|a_log
opt router            softmax_norm  # softmax over all, top-k, renormalize | softmax | sigmoid_norm
opt shared_gate       sigmoid    # shared expert scaled by sigmoid(w . x)
opt hc_mode           dynamic_tanh  # static | dynamic_tanh | sinkhorn
opt ple_mode          gemma3n    # gemma3n-style per-layer input
)QEMAP";
