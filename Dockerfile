FROM python:3.11-slim

WORKDIR /app

# 非rootユーザーの作成
RUN useradd -m -u 1000 appuser

COPY requirements.txt .

# pip自体を最新にしつつインストール
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# 所有権を一般ユーザーに変更
RUN chown -R appuser:appuser /app

# 実行ユーザーを切り替え
USER appuser

CMD ["/bin/bash"]