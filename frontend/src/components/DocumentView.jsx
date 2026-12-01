/**
 * [이 파일이 하는 일]
 * 결과 화면 왼쪽(페이지 그림이 없는 문서 = HWP/HWPX): 꺼낸 블록을 문서 모양으로 위에서부터 펼쳐 그린다.
 * 문단은 문단으로, 표는 표(병합 칸 그대로)로, 그림은 그림으로 보여 주고, 블록을 누르면 오른쪽의 같은 블록으로 간다.
 *
 * [왜 이렇게 했는지]
 * HWP 는 파일 안에 "글자·표 구조"만 있고 종이 위 위치가 없다 ([규칙 3] bbox = null). 원본 그대로 그리려면
 * 한컴 엔진이나 LibreOffice(+ Java, HWP 확장, 한글 글꼴) 가 필요한데, 실험해 보니 설치가 무겁고 그래도 원본과 모양이 달랐다.
 * 그래서 오른쪽 결과와 같은 데이터로 문서 모양을 그린다. 원본의 글꼴·쪽 나눔과는 다르지만,
 * 내용과 표 구조는 원본 그대로이고, 왼쪽과 오른쪽이 항상 정확히 맞는다 (짝짓기 실패가 없다).
 */
import { BLOCK_TYPES } from '../config'
import { TableView } from './BlockItem'

function Body({ block }) {
  const r = block.result
  const edited = r?.edited_text != null
  if (block.type === 'image') {
    // 그림 속 글자(OCR)는 오른쪽 블록에 있다. 왼쪽은 그림만 보여 준다
    return block.image_url ? (
      <img src={block.image_url} alt={block.block_id} loading="lazy" />
    ) : (
      <div className="doc-image-missing">[그림: {block.block_id}] (그림 파일을 꺼낼 수 없는 형식)</div>
    )
  }
  if (block.type === 'table' && r?.status === 'done' && !edited && r?.table?.cells?.length > 0) {
    return <TableView blockId={block.block_id} result={r} />
  }
  const text = edited ? r.edited_text : block.rendered
  if (block.type === 'title') return <h3>{text}</h3>
  return <p>{text}</p>
}

export default function DocumentView({ blocks, selectedId, onSelect, registerBox }) {
  return (
    <div className="doc-view">
      <p className="doc-view-note">
        HWP/HWPX 는 종이 위 위치 정보가 없어, 꺼낸 내용을 문서 모양으로 펼쳐 보여 줍니다. 글꼴·쪽 나눔은 원본과 다를 수 있습니다.
      </p>
      {blocks.map((b) => {
        const color = BLOCK_TYPES[b.type]?.color ?? '#495057'
        const selected = b.block_id === selectedId
        return (
          <div
            key={b.block_id}
            ref={(el) => registerBox(b.block_id, el)}
            className={`doc-block doc-${b.type} ${selected ? 'selected' : ''} ${b.status === 'failed' ? 'failed' : ''}`}
            style={{ '--block-color': color }}
            onClick={() => onSelect(b.block_id, 'left')}
          >
            <span className="doc-block-id">{b.block_id}</span>
            <Body block={b} />
          </div>
        )
      })}
    </div>
  )
}
