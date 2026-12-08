"""One-node, process-shared queue. A retry reconstructs it from verified OSS chunks."""
import sqlite3


def initialize(path, groups, chunks):
    with sqlite3.connect(path,timeout=60) as db:
        db.execute("create table work (gid integer, chunk integer, state integer, primary key(gid,chunk))")
        db.executemany("insert into work values (?,?,0)", ((g,c) for g in range(groups) for c in range(chunks)))
        db.execute("create index state_gid on work(state,gid,chunk)")


def claim(db):
    with db:
        db.execute("begin immediate")
        item=db.execute("select gid,chunk from work where state=0 order by gid,chunk limit 1").fetchone()
        if item:
            db.execute("update work set state=1 where gid=? and chunk=?",item)
        return item


def acknowledge(db,gid,chunk):
    with db:
        db.execute("begin immediate")
        affected=db.execute("update work set state=2 where gid=? and chunk=? and state=1",(gid,chunk))
        assert affected.rowcount==1
        return not db.execute("select 1 from work where gid=? and state!=2 limit 1",(gid,)).fetchone()
