# 语义溯源测试样例

这是一套虚构的消费者维权材料。Word 文书和三份证据来自 `appleweiping/legal-case-automation` 的同一个样例。保留了原文件内容，并附上上游 MIT 许可。原文件的证据编号列在下表末列。[上游样例目录](https://github.com/appleweiping/legal-case-automation/tree/f772d259718b7156e2350e6e67041d362df4ae91/examples/sample-output) · [MIT 许可](./LICENSE)

| 文件 | 用途 | 上游证据 |
| --- | --- | --- |
| [civil_complaint.docx](./civil_complaint.docx) | 民事起诉状初稿，作为待溯源文书 | |
| [case_summary.docx](./case_summary.docx) | 同案摘要，可替换起诉状作为输入 | |
| [payment.png](./payment.png) | 付款凭证，金额为 6,800 元，付款时间为 2026 年 5 月 1 日 | E004 |
| [class-notice.jpg](./class-notice.jpg) | 培训宣传图，含凭成绩单全额退费的承诺 | E003 |
| [contract.pdf](./contract.pdf) | 合同扫描件，含付款和课程起始条款 | E005 |

## 验证网页流程

按[工作台说明](../../README.md)配置 `DOCLING_WEB_EMBEDDING_DIR` 和 `DOCLING_WEB_OCR_ARTIFACTS_DIR`，启动语义溯源服务。打开 `/workspace/provenance.html`，上传 `civil_complaint.docx`，再分别上传上表中的三份证据并运行匹配。页面每次接收一份证据文件。

- 用合同第二条、第三条核对近似原文是否能定位到正确识别框。
- 用付款凭证核对金额、收款方和日期是否能找到对应原图。它们分属不同 OCR 行，单条候选可能只覆盖部分事实。
- 用宣传图核对改变措辞后能否找到退费承诺，同时检查结果是否保留了「未通过初试」这一条件。

也可以在 Colab 打开 [e5-check.ipynb](./e5-check.ipynb)，使用固定版本的 E5 比较候选排序。Notebook 包含从样例整理出的文字，以及用于核查金额、否定词和付款条件的人工反例。它只测试文本检索。

此前用本地 ONNX OCR 与字符相似度基线跑过这批材料。正式 E5 的端到端分数仍需在权重可用的环境中验证。
