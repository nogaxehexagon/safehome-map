# 안심동네 안전도 ML 파이썬 프로젝트

Google Colab과 Visual Studio Code(VS Code) 모두에서 바로 실행할 수 있는 파이썬 기반 안전도 ML 프로젝트입니다.

## 1. Visual Studio Code에서 실행하기
1. 압축 해제한 폴더를 VS Code로 엽니다.
2. 터미널에서 패키지를 설치합니다:
   ```bash
   pip install -r requirements.txt
   ```
3. **(선택) 최신 카카오맵 연동 설정:**
   * `.env.example` 파일을 복사해 `.env` 파일을 만들고, 카카오 디벨로퍼스에서 발급받은 `JavaScript 키`를 입력합니다.
   * 카카오 디벨로퍼스 `JavaScript SDK 도메인`에 `http://localhost:8000` 과 `http://127.0.0.1:8000` 을 등록합니다.
4. 서버 실행:
   ```bash
   uvicorn safety_api:app --reload --port 8000
   ```
   브라우저에서 `http://localhost:8000` 에 접속하면 `.env`에 키가 있을 때는 **최신 카카오맵**으로, 키가 없을 때는 기본 지도로 자동 실행됩니다.
5. 전체 ML 파이프라인 재학습:
   ```bash
   python run_pipeline.py
   ```

## 2. Google Colab에서 실행하기
1. Google Colab에서 `safehome_safety_ml.ipynb` 파일을 엽니다.
2. 첫 번째 셀을 실행해 `safehome_python_project.zip` 파일을 업로드하고 순서대로 실행합니다.
