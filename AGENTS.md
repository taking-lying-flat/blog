# 博客维护

## 工作入口

- 文章正文、代码讲解、Lake 与资源：[博客写作](.agents/skills/blog-writing/SKILL.md)
- 排版修改、数值与检查：[博客排版](.agents/skills/blog-typography/SKILL.md)
- Keep Digging 贡献统计：[开源贡献](.agents/skills/blog-contributions/SKILL.md)
- 推送与发布：[发布流程](.agents/skills/blog-quick-publish/SKILL.md)

## 站点构建

构建入口为 `site/build.ts`，文章登记在 `site/posts.ts`，浏览器入口为 `site/reader.ts`，共用样式在 `site/css/`。

页面、内容或构建器改动后，在仓库根目录运行 `npm --prefix site run build`，验证受影响的功能。仅整理仓库文档、技能或核对已发布样式时无需构建。
