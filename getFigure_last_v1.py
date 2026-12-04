
# !pip install "PyMuPDF>=1.26.6,<2"
# python -m pip install 'PyMuPDF>=1.26.6,<2'

import zipfile
from pathlib import Path

import pymupdf
from IPython.display import Image, display


# ==================================================
# 사용자 설정
# ==================================================

INPUT_PATH = "./_documents/paper_1/source/original.pdf"
OUTPUT_PATH = "/workspaces/study_with_characters/_documents/paper_1/figure"

DPI = 300              # 이미지 저장 해상도
PREVIEW_LIMIT = 3      # 미리보기 개수 (0: 비활성화)
RECURSIVE = True       # 하위 폴더 탐색
CREATE_ZIP = False     # ZIP 파일 생성 여부
USE_GOOGLE_DRIVE = True

PADDING = 4            # 그림 추출 시 여백
MIN_WIDTH = 30         # 최소 그림 너비
MIN_HEIGHT = 24        # 최소 그림 높이
MIN_AREA = 1500        # 최소 그림 면적
MAX_AREA_RATIO = 0.94  # 페이지 대비 최대 그림 면적
OVERLAP_RATIO = 0.90   # 중복 그림 판단 기준

# ==================================================
# 그림 영역 탐색
# ==================================================

def find_figures(page):
    """비트맵 이미지와 벡터 그래프의 후보 영역을 찾습니다."""

    regions = [
        pymupdf.Rect(img["bbox"])
        for img in page.get_image_info()
    ]

    regions.extend(
        page.cluster_drawings(
            x_tolerance=8,
            y_tolerance=8
        )
    )

    candidates = []

    for region in regions:
        region = (
            region * page.rotation_matrix
        ) & page.rect

        area = region.get_area()

        if (
            region.width < MIN_WIDTH
            or region.height < MIN_HEIGHT
            or area < MIN_AREA
        ):
            continue

        if area > page.rect.get_area() * MAX_AREA_RATIO:
            continue

        candidates.append(region)

    # 중복 영역 제거
    figures = []

    for region in sorted(
        candidates,
        key=lambda r: r.get_area(),
        reverse=True
    ):
        if any(
            (region & other).get_area()
            >= OVERLAP_RATIO * region.get_area()
            for other in figures
        ):
            continue

        figures.append(region)

    return sorted(
        figures,
        key=lambda r: (round(r.y0 / 10), r.x0)
    )


# ==================================================
# PDF 파일 목록 탐색
# ==================================================

def find_pdf_files(input_path):
    """단일 PDF 또는 폴더 내 PDF 파일을 탐색합니다."""

    input_path = Path(input_path).expanduser()

    if not input_path.exists():
        raise FileNotFoundError(
            f"입력 경로가 존재하지 않습니다: {input_path}"
        )

    # 단일 PDF 파일
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError("입력 파일이 PDF가 아닙니다.")

        return [input_path]

    # 폴더 내 PDF 파일
    if input_path.is_dir():
        iterator = (
            input_path.rglob("*")
            if RECURSIVE
            else input_path.glob("*")
        )

        return sorted(
            path for path in iterator
            if path.is_file()
            and path.suffix.lower() == ".pdf"
        )

    raise ValueError("올바르지 않은 입력 경로입니다.")


# ==================================================
# PDF 그림 추출
# ==================================================

def extract_pdfs(input_path, output_path):

    input_path = Path(input_path).expanduser()
    output_path = Path(output_path).expanduser()

    try:
        pdf_files = find_pdf_files(input_path)
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"[오류] {error}")
        return

    if not pdf_files:
        print("지정된 경로에 PDF 파일이 없습니다.")
        return

    output_path.mkdir(parents=True, exist_ok=True)

    base_path = (
        input_path.parent
        if input_path.is_file()
        else input_path
    )

    total = 0
    success_count = 0
    skipped_count = 0
    error_count = 0

    previews = []
    saved_files = []

    print("=" * 60)
    print(f"입력 경로: {input_path}")
    print(f"출력 경로: {output_path}")
    print(f"PDF 파일: {len(pdf_files)}개")
    print(f"저장 해상도: {DPI} DPI")
    print("=" * 60)

    for index, pdf_path in enumerate(pdf_files, start=1):

        count = 0

        print(
            f"\n[{index}/{len(pdf_files)}] "
            f"{pdf_path.name}"
        )

        try:
            with pymupdf.open(str(pdf_path)) as doc:

                if doc.needs_pass:
                    print("[건너뜀] 암호화된 PDF입니다.")
                    skipped_count += 1
                    continue

                # 원본 하위 폴더 구조 유지
                relative_parent = (
                    pdf_path.parent.relative_to(base_path)
                )

                save_dir = output_path

                save_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                for page in doc:

                    figures = find_figures(page)

                    for number, region in enumerate(
                        figures,
                        start=1
                    ):

                        clip = (
                            region
                            + (
                                -PADDING,
                                -PADDING,
                                PADDING,
                                PADDING
                            )
                        ) & page.rect

                        pix = page.get_pixmap(
                            clip=clip,
                            dpi=DPI,
                            alpha=False,
                            annots=False
                        )

                        filename = (
                            f"page_{page.number + 1:03d}"
                            f"_pic_{number:02d}.png"
                        )

                        save_path = save_dir / filename

                        pix.save(str(save_path))

                        saved_files.append(save_path)

                        count += 1
                        total += 1

                        # 미리보기 생성
                        if len(previews) < PREVIEW_LIMIT:

                            thumb = page.get_pixmap(
                                clip=clip,
                                dpi=90,
                                alpha=False,
                                annots=False
                            )

                            previews.append(
                                (
                                    save_path,
                                    thumb.tobytes("png")
                                )
                            )

                success_count += 1

                print(f"[완료] 그림 후보 {count}개 저장")

        except (RuntimeError, ValueError, OSError) as error:

            error_count += 1

            print(f"[오류] {error}")
            print(f"오류 발생 전 저장: {count}개")

    # ==================================================
    # 결과 미리보기
    # ==================================================

    if previews:

        print("\n" + "=" * 60)
        print("추출 이미지 미리보기")
        print("=" * 60)

        for path, png in previews:
            print(path.relative_to(output_path))
            display(Image(data=png))

    # ==================================================
    # 최종 결과
    # ==================================================

    print("\n" + "=" * 60)
    print("작업 종료")
    print("=" * 60)
    print(f"전체 PDF: {len(pdf_files)}개")
    print(f"처리 완료: {success_count}개")
    print(f"건너뜀: {skipped_count}개")
    print(f"오류 발생: {error_count}개")
    print(f"추출 이미지: {total}개")
    print(f"저장 경로: {output_path}")
    print("=" * 60)

    if total == 0:
        print("자동 감지된 그림이 없습니다.")


# ==================================================
# 실행
# ==================================================

extract_pdfs(INPUT_PATH, OUTPUT_PATH)
