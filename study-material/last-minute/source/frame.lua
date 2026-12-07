-- Turns the first H1 into a styled title block, the first blockquote into a subtitle,
-- and (if meta cols=2) wraps the rest in two columns.
local stringify = pandoc.utils.stringify
function Table(tbl)
  for _, row in ipairs(tbl.head.rows) do
    for _, cell in ipairs(row.cells) do
      for _, b in ipairs(cell.contents) do
        if b.t == "Plain" or b.t == "Para" then
          local c = pandoc.List({pandoc.RawInline("latex", "{\\color{navy}\\bfseries ")})
          c:extend(b.content); c:insert(pandoc.RawInline("latex", "}"))
          b.content = c
        end
      end
    end
  end
  return tbl
end
function Pandoc(doc)
  local blocks, out = doc.blocks, {}
  local cols = tonumber(stringify(doc.meta.cols or "1"))
  local i = 1
  local title, sub = "", ""
  if blocks[i] and blocks[i].t == "Header" then title = stringify(blocks[i]); i = i + 1 end
  if blocks[i] and blocks[i].t == "BlockQuote" then sub = stringify(blocks[i]); i = i + 1 end
  local big = (cols == 2) and "\\fontsize{15}{17}" or "\\fontsize{21}{25}"
  local subsz = (cols == 2) and "\\fontsize{6.8}{8.2}" or "\\fontsize{9}{12}"
  table.insert(out, pandoc.RawBlock("latex",
    "\\noindent{\\color{navy}" .. big .. "\\selectfont\\bfseries " .. title .. "}\\par\\vspace{2pt}"
    .. "{\\color{navy!70}" .. subsz .. "\\selectfont " .. sub .. "}\\par\\vspace{3pt}"
    .. "{\\color{accent}\\rule{\\linewidth}{1.1pt}}\\par\\vspace{" .. ((cols==2) and "3pt" or "8pt") .. "}"))
  if cols == 2 then table.insert(out, pandoc.RawBlock("latex", "\\begin{multicols}{2}")) end
  for j = i, #blocks do table.insert(out, blocks[j]) end
  if cols == 2 then table.insert(out, pandoc.RawBlock("latex", "\\end{multicols}")) end
  return pandoc.Pandoc(out, doc.meta)
end
