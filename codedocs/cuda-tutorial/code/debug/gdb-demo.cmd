set pagination off
set cuda break_on_launch application
run
break paged_attention_demo.cu:182 if blockIdx.x == 5 && threadIdx.x == 41
set cuda break_on_launch none
continue
cuda kernel block thread
info locals
print token_idx
print partial
print qk
print k_ptr - k_cache
print q_vecs[1][0]
print *(HVec<4>*)(k_ptr + 4)
print logits
cuda thread (40,0,0)
print partial
print qk
info cuda warps
delete
continue
