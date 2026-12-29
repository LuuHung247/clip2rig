# Head size

How large a head is cannot be measured reliably on drawings, but it is plain to
see. It is one fact per person: say it once and every shot, film and export
follows the figure's size from it. Nothing is tracked again.

1. `python3 tools/rigctl.py head-size JOB --sheet` prints one line per
   distinct shot size (`frame`, today's `radius` in video pixels) and the path of
   a picture with that circle drawn. Open the picture.
2. For each tile decide: the circle fits the whole head (hair and hat included,
   ears of an animal not), or it should be `N` px. Judge `N` against the printed
   radius: a circle that needs to be half again as wide is `1.5 * radius`.
3. Where one is wrong: `head-size JOB --set FRAME N`. That sets the shot of
   FRAME only.
4. Only if the other shots are wrong by the same ratio, add `--everywhere`:
   every shot without its own mark is made larger or smaller by that ratio
   (`following` in the answer lists the ratio and shots). One mark does this,
   the newest.
5. Run `--sheet` again after every `--set` and set any tile still wrong (one
   mark per shot, the newer replaces it).
6. `head-size JOB` lists the marks; `--remove ID`, `--clear` and `--undo` take
   them back. A re-run that changes the anchors drops them.

Leave a circle alone when it fits or when no tile shows the head clearly. A mark
a person set is changed only by a person.
