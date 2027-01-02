/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

function Stream(worker, type)
{
    const lines = [];
    const waiters = [];

    let closed = false;
    let failure;

    function push(text)
    {
        if (closed) return;
        const waiter = waiters.shift();

        if (waiter)
            waiter.resolve({value: text, done: false});
        else
            lines.push(text);
    }

    function close(error)
    {
        if (closed) return;
        closed = true;
        failure = error;
        while (waiters.length) {
            const waiter = waiters.shift();

            if (error)
                waiter.reject(error);
            else
                waiter.resolve({value: undefined, done: true});
        }
    }

    worker.addEventListener("message", ({data}) =>
    {
        if (data?.type === type)
            push(data.text);
    });

    function next()
    {
        if (lines.length)
            return Promise.resolve({
                value: lines.shift(),
                done: false
            });

        if (failure)
            return Promise.reject(failure);

        if (closed)
            return Promise.resolve({
                value: undefined,
                done: true
            });

        return new Promise((resolve, reject) =>
            waiters.push({resolve, reject})
        );
    }

    return {next, close, [Symbol.asyncIterator]() {return this;}}
}


export function Lc0(network, {args = []} = {})
{
    const worker = new Worker(new URL("worker.js", import.meta.url), {type: "module"})

    let state = "starting";
    let commands = [];

    let resolveReady;
    let rejectReady;

    const ready = new Promise((resolve, reject) => {
        resolveReady = resolve;
        rejectReady = reject;
    });

    const stdout = Stream(worker, "stdout");
    const stderr = Stream(worker, "stderr");

    function fail(error)
    {
        if (state === "finished" || state === "failed")
            return;

        const starting = state === "starting";
        state = "failed";

        if (starting)
            rejectReady(error);

        stdout.close(error);
        stderr.close(error);

        worker.terminate();
    }

    worker.addEventListener("message", ({data}) => {
        if (data?.type === "init" && state === "starting") {
            try {
                worker.postMessage({network, args}, [network]);
            }
            catch (error) {
                fail(error);
            }
        }

        if (data?.type === "ready" && state === "starting") {
            state = "ready";
            resolveReady();

            for (const command of commands)
                worker.postMessage(command);

            commands = [];
        }

        if (data?.type === "error")
            fail(new Error(data.message));
    });

    worker.addEventListener("error", event => {
        fail(event.error ?? new Error(event.message));
    });

    worker.addEventListener("messageerror", () => {
        fail(new Error("Lc0 worker message deserialization failed"));
    });

    function post(command)
    {
        if (state === "finished" || state === "failed")
            throw new Error("Cannot post command to a finished Lc0 instance");

        command = String(command);

        if (state === "starting")
            commands.push(command);
        else
            worker.postMessage(command);
    }

    function finish()
    {
        if (state === "finished" || state === "failed")
            return;

        const starting = state === "starting";
        state = "finished";

        if (starting)
            rejectReady(new Error("Lc0 terminated during initialization"));

        worker.terminate();
        stdout.close();
        stderr.close();
    }

    return Object.freeze({
        post,
        finish,
        ready,
        stdout,
        stderr,

        get finished() {return state === "finished" || state === "failed";}
    });
}
