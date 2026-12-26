set pagination off
set cuda break_on_launch application
run 2
break small_attention.cu:52 if threadIdx.x == 2
set cuda break_on_launch none
continue
cuda kernel block thread
print t
print score
print top
print sum
cuda thread (3,0,0)
print t
print score[t]
info cuda threads
delete
continue
