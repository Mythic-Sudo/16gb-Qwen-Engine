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
key hc_n           {arch}.hyper_connection.count|{arch}.hyper_connection.expansion|{arch}.hc.expansion|{arch}.hyper_connections
key hc_rank        {arch}.hyper_connection.low_rank
key n_nextn        {arch}.nextn_predict_layers
key ple_ngram      {arch}.ple.ngram_size
key ple_heads      {arch}.ple.heads_per_ngram
key ple_conv       {arch}.ple.conv_kernel
key ple_pad        {arch}.ple.eos_token_id
key ple_layers     {arch}.ple.layers
key ple_mult       {arch}.ple.layer_multipliers
key ple_offsets    {arch}.ple.head_offsets
key ple_vocab      {arch}.ple.head_vocab_sizes
key idx_heads      {arch}.attention.indexer.head_count
key idx_dim        {arch}.attention.indexer.key_length
key idx_topk       {arch}.attention.indexer.top_k
key compress       {arch}.attention.compress_ratios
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
# fused [q|k|v] (flat, as attn_qkv) followed by the z rows (qwen4exp)
role ssm_qkvz_flat blk.{L}.attn_qkv_gate.weight
role ssm_z         blk.{L}.attn_gate.weight|blk.{L}.ssm_z.weight
role ssm_ba        blk.{L}.ssm_ba.weight|blk.{L}.ssm_beta_alpha.weight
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
role hc_attn_norm    blk.{L}.hc_attn_norm.weight|blk.{L}.hc_attn.norm|blk.{L}.attn_hc_norm.weight
role hc_ffn_static   blk.{L}.hc_ffn.static|blk.{L}.ffn_hc_static.weight
role hc_ffn_dyn      blk.{L}.hc_ffn.dynamic|blk.{L}.ffn_hc_dynamic.weight
role hc_ffn_scale    blk.{L}.hc_ffn.scale|blk.{L}.ffn_hc_scale.weight
role hc_ffn_norm     blk.{L}.hc_ffn_norm.weight|blk.{L}.hc_ffn.norm|blk.{L}.ffn_hc_norm.weight
role hc_out          hc_out.weight|output_hc.weight
# gated residual streams (qwen4exp): per-stream RMSNorm, down (low rank + n write logits), up (read gates)
role hc_attn_down    blk.{L}.hc_attn_down_inject.weight
role hc_attn_up      blk.{L}.hc_attn_up.weight
role hc_ffn_down     blk.{L}.hc_ffn_down_inject.weight
role hc_ffn_up       blk.{L}.hc_ffn_up.weight
role hc_out_norm     output_hc_norm.weight
role hc_out_down     output_hc_down.weight
role hc_out_up       output_hc_up.weight

# sparse-attention indexer (qwen4exp QSA): loaded, not used yet (attention is dense, see LIMITS.md)
role idx_q           blk.{L}.indexer.q_proj.weight
role idx_k           blk.{L}.indexer.k_proj.weight
role idx_q_norm      blk.{L}.indexer.q_norm.weight
role idx_k_norm      blk.{L}.indexer.k_norm.weight

# n-gram memory (qwen4exp "ple", Engram-style): hashed n-gram rows, per-stream keys, shared value
role eg_key          blk.{L}.ple_key.weight
role eg_value        blk.{L}.ple_value.weight
role eg_conv         blk.{L}.ple_conv1d.weight
role eg_norm_q       blk.{L}.ple_norm_query.weight
role eg_norm_k       blk.{L}.ple_norm_key.weight
role eg_norm_c       blk.{L}.ple_norm_conv.weight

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
opt hc_mode           auto       # auto | gated_residual | static | dynamic_tanh
opt hc_split          read_first # gated residual down rows: read_first [rank | n] | write_first [n | rank]
opt hc_init           copy       # streams at the start: copy (embedding in every stream) | first (stream 0 only)
opt hc_norm_plus_one  auto       # gated-residual / n-gram norms zero-centered (1+w): auto|yes|no
opt ple_mode          auto       # auto | engram | gemma3n | off (ignore the per-layer tables; diagnostics only)
opt eg_hash           xor_cur_first  # xor_cur_first: x_t*m0 ^ x_t-1*m1 ^ .. | xor_old_first | add_cur_first
opt eg_pad            ple_pad    # id before the first token: ple_pad (ple.eos_token_id) | skip (zero rows)
opt eg_dilation       ngram      # n-gram conv dilation: ngram (= ple.ngram_size) | 1
opt eg_where          before     # n-gram memory added to the streams: before | after the layer
)QEMAP";
