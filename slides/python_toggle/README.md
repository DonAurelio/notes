# iprof: analyzing a region of code

```python
# model.py
import torch
import thapi

with thapi.region():
    x = torch.randn(2048, 2048, device="cpu")
y = torch.matmul(x, x)
```

### Region: implicit

```bash
iprof -- python model.py
```

```text
BACKEND_PYTORCH | 1 Hostnames | 1 Processes | 1 Threads | 

                     Name |    Time | Time(%) | Calls | Average |     Min |     Max |         
              aten::randn | 28.15ms |  50.07% |     1 | 28.15ms | 28.15ms | 28.15ms |         
            aten::normal_ | 28.00ms |  49.80% |     1 | 28.00ms | 28.00ms | 28.00ms |         
aten::empty.memory_format | 73.49us |   0.13% |     1 | 73.49us | 73.49us | 73.49us |         
                    Total | 56.22ms | 100.00% |     3 |                                       
```

### Region: explicit

```bash
iprof -- python model.py
```

```text
BACKEND_PYTORCH | 1 Hostnames | 1 Processes | 1 Threads | 

                     Name |    Time | Time(%) | Calls | Average |     Min |     Max |         
              aten::randn | 24.99ms |  31.25% |     1 | 24.99ms | 24.99ms | 24.99ms |         
            aten::normal_ | 24.84ms |  31.06% |     1 | 24.84ms | 24.84ms | 24.84ms |         
             aten::matmul | 15.05ms |  18.82% |     1 | 15.05ms | 15.05ms | 15.05ms |         
                 aten::mm | 15.03ms |  18.79% |     1 | 15.03ms | 15.03ms | 15.03ms |         
aten::empty.memory_format | 65.22us |   0.08% |     1 | 65.22us | 65.22us | 65.22us |         
       aten::resolve_conj |  4.31us |   0.01% |     3 |  1.44us |   226ns |  3.85us |         
                    Total | 79.97ms | 100.00% |     8 |                                       
```

🔗 [Timeline](https://ui.perfetto.dev/#!/?url=https://raw.githubusercontent.com/DonAurelio/notes/main/slides/python_toggle/iprof_timeline_without_toggle.pftrace)
📄 [Full tally](iprof_summary_without_toggle.txt)

```bash
iprof --region-only -- python model.py
```

```text
BACKEND_PYTORCH | 1 Hostnames | 1 Processes | 1 Threads | 

                     Name |    Time | Time(%) | Calls | Average |     Min |     Max |         
              aten::randn | 28.15ms |  50.07% |     1 | 28.15ms | 28.15ms | 28.15ms |         
            aten::normal_ | 28.00ms |  49.80% |     1 | 28.00ms | 28.00ms | 28.00ms |         
aten::empty.memory_format | 73.49us |   0.13% |     1 | 73.49us | 73.49us | 73.49us |         
                    Total | 56.22ms | 100.00% |     3 |                                       
```
🔗 [Timeline](https://ui.perfetto.dev/#!/?url=https://raw.githubusercontent.com/DonAurelio/notes/main/slides/python_toggle/iprof_timeline_with_toggle.pftrace)
📄 [Region tally](iprof_summary_with_toggle.txt)

