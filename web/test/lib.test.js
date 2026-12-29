import test from "node:test";
import assert from "node:assert/strict";
import {toScores,inputWarnings,spread} from "../src/lib.js";

test("the operating threshold maps to 0.5",()=>{
  const t=0.1,[s]=toScores([Math.log(t/(1-t))],"sigmoid",[t]);
  assert.ok(Math.abs(s-0.5)<1e-9);
});
test("softmax sums to one",()=>assert.ok(Math.abs(toScores([1000,1001],"softmax").reduce((a,b)=>a+b)-1)<1e-9));
test("colour and flat images are warned",()=>{
  assert.equal(inputWarnings(new Uint8ClampedArray([200,20,20,255,200,20,20,255]),512,512).length,2);
});
test("grey, contrasted images pass",()=>assert.deepEqual(inputWarnings(new Uint8ClampedArray([0,0,0,255,255,255,255,255]),512,512),[]));
test("spread reports operating-point flips",()=>assert.deepEqual(spread([[0.4],[0.6]]),[{min:0.4,max:0.6,flips:true}]));
