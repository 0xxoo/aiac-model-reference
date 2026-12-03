# 生成模型权重参考值

在 GitHub 仓库的 **Actions → Generate model reference → Run workflow** 中填写公开的 Hugging Face 模型仓库和完整的 40 位小写提交 SHA。默认模型是 `Qwen/Qwen2.5-0.5B-Instruct`。运行成功后，在该次运行页面的 **Artifacts** 中下载 `model-reference`，解压得到 `model-reference.json`。

工作流从指定提交下载所有 `.safetensors` 权重和计算节点识别的加载文件，包括模型配置、分片索引和分词器文件。下载时逐文件核对 Hugging Face 提供的 LFS SHA-256 或 Git blob ID。运行器需要能容纳这些文件的可用磁盘空间。

生成的 JSON 用 `repo_id` 和 `revision` 标明 Hugging Face 源仓库和提交。`measurement.files` 包含每个权重文件的相对路径、字节数和 SHA-256。`measurement.root` 是按相对路径的 UTF-8 字节排序之后计算的权重 Merkle 根。`measurement.metadata` 单独列出加载文件的摘要。审批模型参考值时，同时核对来源、提交、权重根和加载文件清单。

本机也可以运行同一条生成命令。

```sh
python3 generate_reference.py \
  --repo-id Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --output model-reference.json
```

计算节点使用仓库根目录的 `model_merkle.py` 定义的测量算法。
