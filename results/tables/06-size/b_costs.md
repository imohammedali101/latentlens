| method | seed | code_size | dtype | index_bytes | model_bytes | build_seconds | median_ms |
|---|---|---|---|---|---|---|---|
| raw |  | 784 | torch.float32 | 172480000 | 0 | 0.0001 | 1.9225 |
| raw uint8 (stored images) |  | 784 | torch.uint8 | 43120000 | 0 |  |  |
| pca2 |  | 2 | torch.float32 | 440000 | 9408 | 0.0009 | 0.6132 |
| pca16 |  | 16 | torch.float32 | 3520000 | 53312 | 0.0015 | 0.4009 |
| vae_z2 | 1628 | 2 | torch.float32 | 440000 | 3349904 | 0.0218 | 0.6678 |
| vae_z16 | 1628 | 16 | torch.float32 | 3520000 | 3378688 | 0.0372 | 0.6575 |
| vae_z2 | 1629 | 2 | torch.float32 | 440000 | 3349904 | 0.0354 | 0.6995 |
| vae_z16 | 1629 | 16 | torch.float32 | 3520000 | 3378688 | 0.0211 | 0.6755 |
