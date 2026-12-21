import fs from 'node:fs'
import path from 'node:path'
import {pathToFileURL} from 'node:url'
const dir=path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool')
const json=f=>JSON.parse(fs.readFileSync(f,'utf8').replace(/^\uFEFF/,''))
const pkg=json(dir+'/package.json')
const {Workbook,SpreadsheetFile}=await import(pathToFileURL(path.join(dir,pkg.main||pkg.exports['.'])))
const base=process.argv[2]||'local_models/results'
const book=Workbook.create()
const runs=[['实验','目录编号','模式','运行结果','窗口 (秒)','请求数','峰值 (MiB)','恢复声音 (秒)','恢复画面 (秒)','最早恢复 (秒)','HTTP 409 次数','失败事件']]
const req=[['目录编号','序号','用途','服务首音帧 (秒)','客户端首声 (秒)','客户端首视频 (秒)','回复 FPS','首 PCM (秒)','请求 ID']]
for(const [folder,label] of [['02long','长测'],['02interrupt','打断']]){
 if(!fs.existsSync(base+'/'+folder))continue
 for(const id of fs.readdirSync(base+'/'+folder).sort()){
 const d=base+'/'+folder+'/'+id+'/'
 if(!fs.existsSync(d+'run.json'))continue
 const run=json(d+'run.json'),m=fs.existsSync(d+'client_metrics.json')?json(d+'client_metrics.json'):{}
 const logs=fs.readFileSync(d+'server.stderr.log','utf8')
 const events=fs.existsSync(d+'service_events.jsonl')?fs.readFileSync(d+'service_events.jsonl','utf8').split(/\r?\n/).filter(Boolean).map(JSON.parse):[]
 const i=m.interruptions?.[0]
 runs.push([label,id,run.mode,run.status,m.observed_duration_s,m.request_count,run.gpu_sampling?.gpu_total_dedicated_peak_mib,i?.interrupt_to_first_audio_s,i?.interrupt_to_first_video_frame_s,i?.interrupt_to_first_valid_media_s,(logs.match(/HTTP Error 409/g)||[]).length,m.failures?.map(x=>x.event).join(',')||run.error||''])
 for(const [n,x] of (m.metrics||[]).entries()){
 const pcm=events.find(e=>e.request_id===x.request_id&&e.event==='tts_first_pcm')
 req.push([id,n+1,x.interruption_recovery?'打断新句':'普通',x.tts_first_server_audio_s,x.client_first_non_silent_audio_s,x.client_first_reply_video_frame_s,x.client_reply_fps,pcm?pcm.elapsed_ms/1000:null,x.request_id])
 }
 }
}
function tab(name,rows,widths){
 const s=book.worksheets.add(name),r=s.getRangeByIndexes(0,0,rows.length,widths.length)
 r.values=rows.map(row=>row.map(v=>v??null))
 r.format.rowHeight=22
 widths.forEach((w,i)=>s.getRangeByIndexes(0,i,1,1).format.columnWidth=w)
 const h=s.getRangeByIndexes(0,0,1,widths.length)
 h.format.fill='#16465C';h.format.font={bold:true,color:'#FFFFFF'}
 s.freezePanes.freezeRows(1)
}
tab('运行记录',runs,[10,37,10,16,14,10,16,18,18,18,18,60])
tab('逐请求计时',req,[37,9,14,21,22,23,15,18,46])
tab('人工复核',[['场景','轮次','旧语音停止 (秒)','新声恢复 (秒)','残音或卡顿','时间点与观察','评审人'],...Array.from({length:5},(_,i)=>['文本切换',i+1,null,null,null,null,null]),['三分钟回放',1,null,null,null,null,null]],[18,10,21,20,24,56,16])
console.log(runs,req.length)
await (await SpreadsheetFile.exportXlsx(book)).save(process.argv[3]||'experiments_results/E2E02-records.xlsx')
