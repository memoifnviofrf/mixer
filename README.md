# Vocal Mix AI MVP — Cloud deployment

## Renderでの起動

1. このフォルダの中身をGitHubの新しいリポジトリにアップロードします。
2. Renderで **New → Blueprint** を選び、GitHubリポジトリを接続します。
   - または **New → Web Service** を選び、同じリポジトリを接続します。
3. `render.yaml` を使う場合はBlueprintとして作成します。
4. Web Serviceを手動作成する場合は次の設定を使います。
   - Runtime: Python 3
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Deploy完了後、発行された `https://....onrender.com` を開きます。
6. `https://....onrender.com/health` が `{"status":"ok", ...}` を返せば起動確認完了です。

## ローカル起動

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

ブラウザで `http://127.0.0.1:8000` を開きます。

## 注意

- この版はクラウド動作確認用のMVPです。大きな音源や長時間音源では無料プランのメモリ制限に達する可能性があります。
- Render無料Web Serviceは一定時間アクセスがないと停止し、次回アクセス時に起動し直します。
- 無料環境のファイルシステムは永続保存用ではありません。このアプリは処理済みファイルをレスポンスとして返し、音源を永続保存しません。
- 外部公開前に、利用者認証、アップロードサイズ制限、ジョブキュー、処理時間制限、エラー処理を追加してください。
- 本MVPはプロ品質を保証しません。AIによる聴感判断、ピッチ補正、LUFS/True Peak測定などは未実装です。
