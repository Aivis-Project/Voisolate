# Voisolate

## Development

```bash
# 依存関係をインストール
uv venv
uv sync

# リント・フォーマット・テスト
uv run task lint    # リンター&型チェック実行（自動修正）
uv run task format  # フォーマッター実行
uv run task test    # テスト実行

# CLI コマンド実行
uv run voisolate --help
```
