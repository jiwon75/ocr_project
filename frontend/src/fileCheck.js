/**
 * [이 파일이 하는 일]
 * 업로드 전에 브라우저에서 파일 하나를 검사한다: 확장자, 크기(VITE_MAX_FILE_SIZE_MB).
 * 파일 1개 업로드(UploadPanel)와 폴더 일괄 변환(BatchPanel)이 같은 기준을 쓰도록 한 곳에 둔다.
 */
import { ACCEPT_EXTENSIONS, MAX_FILE_SIZE_MB } from './config'

/** 확장자(소문자, 점 없이). 없으면 '' */
export function extOf(name) {
  return name.includes('.') ? name.split('.').pop().toLowerCase() : ''
}

/** 문제가 있으면 사용자용 문장, 통과하면 '' 를 돌려준다 */
export function fileProblem(f) {
  const ext = extOf(f.name)
  if (!ACCEPT_EXTENSIONS.includes(ext)) {
    return `지원하지 않는 형식입니다 (.${ext || '없음'}). ${ACCEPT_EXTENSIONS.join(', ')} 파일만 가능합니다.`
  }
  // [규칙 4] 기준값은 .env 의 VITE_MAX_FILE_SIZE_MB 에서 온다
  if (f.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
    return `파일 크기는 ${MAX_FILE_SIZE_MB}MB 이하만 가능합니다. (선택한 파일: ${(f.size / 1024 / 1024).toFixed(1)}MB)`
  }
  return ''
}

/** 사람이 읽기 쉬운 크기 */
export function sizeText(bytes) {
  return bytes >= 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`
}
