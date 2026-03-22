from transformers import AutoModel, AutoTokenizer
# 第一次运行会自动下载
model = AutoModel.from_pretrained("hfl/chinese-roberta-wwm-ext")
tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
