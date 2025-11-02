// convert.js：jdown批量转换MD到JSON的脚本
const jdown = require('jdown');
const fs = require('fs');

// 配置jdown：保留代码块、LaTeX公式，提取章节元数据
const config = {
  parseMd: {
    markedOptions: {
      gfm: true,          // 支持GitHub风格MD（含代码块```cuda）
      breaks: true,        // 保留换行符（适配公式换行）
      tables: true         // 支持表格（若MD中有知识点表格）
    },
    // 提取元数据：将MD文件名作为“章节标签”，方便后续清洗
    metadata: (file) => ({
      chapter: file.name.replace('.md', ''),  // 如“ch2_cuda”
      source: `PMPP教材-${file.name.replace('.md', '')}`  // 如“PMPP教材-ch2_cuda”
    })
  }
};

// 执行转换：读取content目录的MD文件，输出JSON
jdown('./content', config)
  .then(content => {
    // 保存为JSON文件（后续清洗用的原始数据）
    const jsonResult = JSON.stringify(content, null, 2);
    fs.writeFileSync('./gpu_raw_json.json', jsonResult, 'utf-8');
    console.log(`✅ 转换完成！`);
    console.log(`📁 共处理 ${Object.keys(content).length} 个MD文件`);
    console.log(`💾 生成JSON文件：D:\\muxi_gpu_dataset\\gpu_raw_json.json`);
  })
  .catch(err => {
    console.error('❌ 转换失败：', err);
  });