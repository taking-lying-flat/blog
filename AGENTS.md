# 博客维护

## 工作入口

- 文章正文、代码讲解、Lake 与资源：[博客写作](.agents/skills/blog-writing/SKILL.md)
- 排版修改、数值与检查：[博客排版](.agents/skills/blog-typography/SKILL.md)
- Keep Digging 贡献统计：[开源贡献](.agents/skills/blog-contributions/SKILL.md)
- 推送与发布：[发布流程](.agents/skills/blog-quick-publish/SKILL.md)

## 站点构建

构建入口为 `site/build.ts`，文章登记在 `site/posts.ts`，浏览器入口为 `site/reader.ts`，共用样式在 `site/css/`。

Papers 正文放 `papers/<主题>/*.lake`，Rollouts 的策略优化笔记放 `rollouts/*.lake`，Diffusers 的生成模型笔记放 `diffusers/*.lake`，Upstream 的开源问题与修复分析放 `upstream/*.lake`。文章与章节开头、目录中的机构或模型图标放 `assets/articles/icon/`，正文插图按用途放 `assets/articles/<分类>/`，背景图与头像放 `assets/site/`。插图分类为 `model`（模型结构）、`diagram`（流程与布局）、`table`（表格）、`chart`（数据图表）、`example`（案例与代码、原文截图）。混合图按主要用途分类，文章资源按内容哈希去重；`keep-digging/` 独立维护。

全站[禁止任何形式的向前兼容和向后兼容](.agents/skills/blog-writing/SKILL.md#禁止兼容)。变更时一次性更新所有引用和调用方，删除旧实现。网址直接替换，不保留旧地址或重定向。文章只使用当前 Lake 格式，不提供 Markdown 导出。

页面、内容或构建器改动后，在仓库根目录运行 `npm --prefix site run build`，验证受影响的功能。仅整理仓库文档、技能或核对已发布样式时无需构建。

移动文章或清理图片时，另运行 `npm --prefix site run check:assets`，核对文章登记、资源引用、未使用图片和内容哈希。
