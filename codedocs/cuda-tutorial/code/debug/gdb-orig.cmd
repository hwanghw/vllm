set pagination off
set cuda break_on_launch application
run
break attention_kernels.cu:297 if blockIdx.x == 5 && threadIdx.x == 41
set cuda break_on_launch none
continue
cuda kernel block thread
print token_idx
print physical_block_number
print physical_block_offset
print qk
print/x k_vecs[0]
print/x k_vecs[15]
print/x q_vecs[thread_group_offset][0]
print kv_head_idx
print VEC_SIZE
print NUM_VECS_PER_THREAD
print x
break attention_kernels.cu:484 if blockIdx.x == 5 && threadIdx.x == 8
continue
print accs
print qk_max
print exp_sum
print logits[20]
delete
continue
